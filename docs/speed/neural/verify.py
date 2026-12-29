"""Recompute the published latency and audit coverage without importing third-party models."""

from pathlib import Path
import csv
import json
import math
import statistics

HERE = Path(__file__).resolve().parent
BOTH = """AxonAD StreamVAE xLSTMAD USAD CNN LSTMAD OmniAnomaly AutoEncoder
TimesNet TranAD FITS Donut AnomalyTransformer TiFAD TiFAD_ZS VETime TSPulse_FT
TSPulse_ZS OFA""".split()
UNI = """Syntropic Syntropic_MP Anlu MOMENT_ZS MOMENT_FT Chronos TimesFM Lag_Llama TimeRCD_MAFT""".split()


def key(r):
    return r["method"], r["task"], int(r["n"])


def main():
    records = json.loads((HERE / "timings.json").read_text())
    with (HERE / "summary.csv").open(encoding="utf-8-sig", newline="") as fh:
        summary = list(csv.DictReader(fh))
    wanted = {
        (name, t, n)
        for name in BOTH + UNI
        for t in ("U" if name in UNI else "UM")
        for n in (2048, 8192)
    }
    table = {key(r): r for r in summary}
    assert len(records) == len(summary) == len(table)
    assert wanted == {key(r) for r in records} == set(table), sorted(
        wanted - set(table)
    )
    for row in records:
        counterpart = table[key(row)]
        assert row["hardware"].startswith("NVIDIA H100")
        assert row["parameters"] == int(counterpart["parameters"]) > 0
        assert row["c"] == (1 if row["task"] == "U" else 19)
        assert row["train"] in (0, 1362 if row["task"] == "U" else 2048)
        assert row["peak_mib"] > 0
        assert len(row["times"]) in (2, 4)
        assert len(row["hashes"]) == len(row["times"])
        assert all(math.isfinite(v) and v > 0 for v in row["times"])
        assert all(len(d) == 64 for d in row["hashes"])
        measured = statistics.median(row["times"][1:])
        assert measured == row["seconds"] == float(counterpart["seconds"])
        assert row["parameters"] == int(
            table[(row["method"], row["task"], 2048)]["parameters"]
        )
    print(
        f"Validated {len(records)} synchronized timings, {len(BOTH) + len(UNI)} methods."
    )


if __name__ == "__main__":
    main()
