"""Verified pre-normalization samples, indexed in the original Corpus address space.

Only the seed-17 30k x 24 schedule and the selection half of validation are
required. Neither crops nor generated long parents are used for TRACE. A
missing replay is an error: the clipped public values are never a fallback.
"""
import argparse
from collections import OrderedDict
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from .data import (Corpus, REPLACEMENT_EDITION, _file_sha256, production_edition,
                   validation_halves)


VERSION = "raw-replay-v1"
INDEX = np.dtype([("uid", "S32")] + [(name, "<i8") for name in
                 ("shard", "T", "N", "x_offset", "y_offset", "old_index")])
ORDER_SHA = "bb264ad0f95454cd56e5dede029b217f2d29caa36adc2d1829d61240f088849d"
UID_SHA = "02968b53ef27f302618368a5b890c1234496e8d9c4563dbf7e1dcd0aecfaee0a"


def _require(condition, reason):
    if not condition:
        raise ValueError(f"{VERSION}: {reason}")


def _read(path):
    return json.loads(path.read_bytes())


def _side(buffer, t, n):
    result, offset = {}, 0
    for key, shape in (("observed", (t, n)), ("time", (t,)), ("channel_valid", (n,)),
                       ("Y", (t,)), ("Y_known", (t,)), ("R", (n,)),
                       ("R_known", (n,)), ("E", (n,))):
        arr = np.ndarray(shape, dtype="<f8" if key == "time" else "?",
                         buffer=buffer, offset=offset)
        result[key] = torch.from_numpy(arr.copy())
        offset += arr.nbytes
    return result


class RawReplay(Corpus):
    """Keep the public table, sampler and ordinal bookkeeping unchanged."""

    def __init__(self, split, raw_cache):
        self.cache = Path(raw_cache)
        split = Path(split)
        name = split.name
        _require(name in ("train", "validation"), "only train/selection are enabled")
        _require(production_edition(split.parent) == REPLACEMENT_EDITION, "wrong release")
        super().__init__(split)
        self.folder = self.cache / VERSION / name
        plan = self.cache / "plans" / name
        schedule = _read(plan / "_SUCCESS")
        receipt = _read(self.folder / "_SUCCESS")
        _require(schedule["pilot"] is False and schedule["split"] == name and
                 receipt == schedule["parts"][VERSION] and receipt["version"] == VERSION and
                 receipt["token"] == schedule["token"], "unpublished or mixed schedule")
        identity = _read(plan.parent / "identity.json")
        _require(identity["indexes"][name] == [self.meta["manifest_sha256"], self.meta["index_sha256"]],
                 "release index differs from replay source")
        for filename in ("17/order.npy", "schedules.json"):
            _require(_file_sha256(plan / filename) == schedule["sha256"][filename], filename)
        audit_path = self.folder / "audit.json"
        _require(_file_sha256(audit_path) == receipt["audit_sha256"], "audit checksum")
        audit = _read(audit_path)
        _require(audit["token"] == receipt["token"] and audit["version"] == VERSION,
                 "replay transaction mismatch")
        index_path = self.folder / "index.npy"
        _require(_file_sha256(index_path) == audit["sha256"]["index.npy"], "index checksum")
        self.raw = np.load(index_path, allow_pickle=False, mmap_mode="r")
        _require(self.raw.shape == self.table.shape and self.raw.dtype == INDEX, "index layout")
        self.order = np.load(plan / "17/order.npy", allow_pickle=False, mmap_mode="r")
        self._verify_order()
        self._hashes = self._verify_manifest(audit)
        self.raw_hashes = {"schedule": _file_sha256(plan / "_SUCCESS"),
                           VERSION: receipt["audit_sha256"]}
        self._maps = OrderedDict()
        self._raw_pid = os.getpid()

    def __getstate__(self):
        return self.split, self.cache

    def __setstate__(self, args):
        self.__init__(*args)

    def _verify_order(self):
        order = self.order
        count = 720_000 if self.split.name == "train" else 168_000
        _require(order.shape == (count,) and order.dtype == np.dtype("<i8") and
                 order.min() >= 0 and order.max() < len(self.table), "invalid replay plan")
        if self.split.name == "train":
            _require(sha256(order.astype("<u4").tobytes()).hexdigest() == ORDER_SHA,
                     "training order changed")
            ids = self.table["id"][order]
            _require(sha256(b"".join(bytes(i) + b"\n" for i in ids)).hexdigest() == UID_SHA,
                     "training identities changed")
        else:
            ids = validation_halves(self.table)[0]
            ids = ids[np.argsort(self.table["id"][ids], kind="stable")]
            _require(np.array_equal(order, ids), "selection half changed")
        for start in range(0, count, 16_384):
            idx = order[start:start + 16_384]
            raw, old = self.raw[idx], self.table[idx]
            _require(np.all(raw["shard"] >= 0) and np.array_equal(raw["old_index"], idx) and
                     np.array_equal(raw["uid"], old["id"]) and np.array_equal(raw["T"], old["t"]) and
                     np.array_equal(raw["N"], old["n"]), "missing or mismatched replay row")

    def _verify_manifest(self, audit):
        # Keep only two binary SHA256 digests per row. Linux DataLoader workers
        # inherit this immutable array; no per-worker Python manifest objects.
        hashes = np.empty(len(self.raw), dtype="V64")
        seen = np.zeros(len(self.raw), dtype=bool)
        manifest, payloads = sha256(), sha256()
        with (self.folder / "manifest.jsonl").open("rb") as stream:
            for line in stream:
                manifest.update(line)
                row = json.loads(line)
                i = row["old_index"]
                _require(0 <= i < len(self.raw) and not seen[i] and row["version"] == VERSION
                         and row["split"] == self.split.name and
                         row["old_manifest_sha256"] == self.meta["manifest_sha256"], "manifest source")
                _require(self.raw[i]["uid"] == row["uid"].encode(), "manifest index UID")
                digest = bytes.fromhex(row["x_sha256"] + row["y_sha256"])
                _require(len(digest) == 64, "array digest width")
                payloads.update(digest)
                hashes[i] = digest
                seen[i] = True
        _require(manifest.hexdigest() == audit["sha256"]["manifest.jsonl"] and
                 payloads.hexdigest() == audit["summary"]["ordered_array_sha256"] and
                 seen.sum() == audit["summary"]["count"] and
                 np.array_equal(seen, self.raw["shard"] >= 0), "manifest or digest inventory")
        hashes.flags.writeable = False
        return hashes

    def _map(self, shard, suffix):
        if self._raw_pid != os.getpid():
            self._maps.clear()
            self._raw_pid = os.getpid()
        key = shard, suffix
        if key not in self._maps:
            path = self.folder / "arrays" / f"{shard:07d}.{suffix}"
            self._maps[key] = np.memmap(path, mode="r", dtype="u1")
            if len(self._maps) > 128:
                self._maps.popitem(last=False)
        self._maps.move_to_end(key)
        return self._maps[key]

    def __getitem__(self, index):
        ordinal = None
        if isinstance(index, tuple):
            ordinal, index = index
        i = int(index)
        if not 0 <= i < len(self.raw):
            raise IndexError(i)
        r = self.raw[i]
        if r["shard"] < 0:
            raise KeyError(f"uncached replay row {i}")
        _require(r["old_index"] == i and r["uid"] == self.table[i]["id"], "row UID")
        t, n, shard = int(r["T"]), int(r["N"]), int(r["shard"])
        x = np.ndarray((t, n), dtype="<f8", buffer=self._map(shard, "f64"), offset=int(r["x_offset"]))
        y = np.ndarray((t * n + 10 * t + 4 * n,), dtype="u1", buffer=self._map(shard, "u8"),
                       offset=int(r["y_offset"]))
        _require(sha256(x).digest() + sha256(y).digest() == bytes(self._hashes[i]),
                 f"payload checksum at row {i}")
        sample = _side(y, t, n)
        sample["values"] = torch.from_numpy(x.copy())
        sample["index"] = i
        if ordinal is not None:
            sample["ordinal"] = int(ordinal)
        return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--raw-cache", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    for name in ("train", "validation"):
        ds = RawReplay(args.dataset / name, args.raw_cache)
        for idx in ds.order[np.linspace(0, len(ds.order) - 1, args.samples, dtype=int)]:
            replay = ds[idx]
            source = Corpus.__getitem__(ds, idx)
            for key in ("observed", "time", "channel_valid", "Y", "Y_known", "R", "R_known", "E"):
                _require(torch.equal(replay[key], source[key]), f"label/mask mismatch {idx} {key}")
            _require(torch.isfinite(replay["values"]).all(), f"nonfinite row {idx}")
        print(json.dumps(dict(split=name, rows=len(ds.order), checked_payloads=args.samples,
                              hashes=ds.raw_hashes)), flush=True)


if __name__ == "__main__":
    main()
