"""Read published numbers from both source PDFs. No original prose or page images are copied."""

import argparse
import csv
from decimal import Decimal as D, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import re
import subprocess

METRICS = ["Affiliation-F", "F1-T", "Standard-F1", "VUS-PR"]
DATASETS = "IOPS MGAB NAB NEK Power SED Stock TODS UCR WSD YAHOO MSL PSM SMAP SMD SWaT".split()
ZERO = ["TimeRCD", "DADA†", "MOMENT†", "TimesFM", "Chronos", "Time MOE", "MovingVar."]
FULL = [
    "TimeRCD",
    "TranAD",
    "USAD",
    "OmniAnomaly",
    "LOF",
    "IForest",
    "Sub-PCA",
    "DCdetector",
    "TFMAE",
]
OPUS = ["Opus 4.8 Loop (ours)", "Time-RCD", *FULL[1:]]
HEADER = ["metric", "method", "source", *DATASETS]
MR = "MR-TRACE(ZS)"
Q = D(".01")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def text_page(p, n):
    import pymupdf

    with pymupdf.open(p) as doc:
        return doc[n - 1].get_text().splitlines()


def posted(p, n, methods):
    raw = subprocess.check_output(
        ["pdftotext", "-f", str(n), "-l", str(n), "-layout", str(p), "-"], stderr=subprocess.PIPE
    )
    out = []
    for ln in raw.decode("utf8").splitlines():
        if len(v := re.findall(r"\d+\.\d{2}∗?", ln)) == 16:
            name = next((m for m in methods if m in ln), None)
            assert name, (ln, p, n)
            out.append((name, v))
    return out


def tables(p, n, offset, names, totals):
    lines = text_page(p, n)
    assert lines[lines.index("IOPS") : lines.index("IOPS") + 16] == DATASETS
    buf = []
    i = lines.index(offset) + 1
    for m in METRICS:
        assert lines[i] == m, (i, lines[i], m)
        i += 1
        for name in names:
            assert lines[i] == name, (p, n, i, name, lines[i])
            values = [re.sub(r"^[123] ", "", v) for v in lines[i + 1 : i + 17]]
            assert all(re.fullmatch(r"\d+\.\d\d∗?", s) for s in values), (p, n, name, m, values)
            t = lines[i + 17 : i + 17 + totals]
            assert all(s.isdigit() for s in t)
            buf.append((m, name, values, list(map(int, t))))
            i += 17 + totals
    return buf


def produce(args):
    z = tables(args.timercd, 7, "Zero-Shot Models", ZERO, 2)
    f = tables(args.timercd, 7, "Full-Shot Models", FULL, 2)
    op = tables(args.opus, 6, "3rd", OPUS, 3)
    ap = tables(
        args.opus,
        15,
        "3rd",
        [
            OPUS[0],
            "GPT 5.6 Terra Loop (ours)",
            "MiniMax 2.5 Loop (ours)",
            "MiniMax ShinkaEvolve (ours)",
            *OPUS[1:],
        ],
        3,
    )
    assert posted(args.timercd, 7, list(dict.fromkeys(ZERO + FULL))) == [
        (name, vs) for m, name, vs, t in z + f
    ]
    assert posted(args.opus, 6, OPUS) == [(name, vs) for m, name, vs, t in op]
    assert [(m, n, v) for m, n, v, t in op] == [(m, n, v) for m, n, v, t in ap if n in OPUS]
    out = {}
    for m, n, v, t in z + f:
        key = (m, n.replace("†", ""))
        assert out.get(key, v) == v
        out[key] = v
    diff = []
    for m, n, v, t in op:
        if n == OPUS[0]:
            out[m, "Opus 4.8 Loop"] = v
        else:
            paper = out[m, n.replace("Time-RCD", "TimeRCD")]
            diff.extend(
                [
                    dict(metric=m, method=n, dataset=q, TimeRCD=tr, Opus=opv)
                    for q, tr, opv in zip(DATASETS, paper, v)
                    if tr != opv
                ]
            )
    print("disagreements", sorted(set(z["method"] for z in diff)), len(diff), diff[:2])
    with (args.output / "paper_disagreements.csv").open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(
            fp, fieldnames=["metric", "method", "dataset", "TimeRCD", "Opus"], lineterminator="\n"
        )
        w.writeheader()
        w.writerows(diff)
    with args.comparison.open(encoding="utf-8-sig") as file:
        records = {row["dataset"]: row for row in csv.DictReader(file)}
    assert list(records) == DATASETS
    for m in METRICS:
        k = m.replace("F1-T", "F1_T")
        arr = [D(records[ds][k + "_Table1_percent"]) for ds in DATASETS]
        assert arr == list(map(D, out[m, "TimeRCD"]))
        out[m, MR] = [
            str(D(records[ds][k + "_MR_percent"]).quantize(Q, rounding=ROUND_HALF_UP))
            for ds in DATASETS
        ]
    assert len(out) == 68
    assert sum(s.endswith("∗") for v in out.values() for s in v) == 40
    # Preserve the authors' original totals only as an audit, never reuse them in the expanded ranking.
    counts = []
    for rs in (z, f, op):
        mismatches = []
        for m, n, v, t in rs:
            ranks = [
                1
                + sum(
                    D(other[j]) > D(x)
                    for q, b, other, _ in rs
                    if q == m and not other[j].endswith("∗")
                )
                for j, x in enumerate(v)
                if not x.endswith("∗")
            ]
            computed = [ranks.count(r) for r in range(1, len(t) + 1)]
            if computed != t:
                mismatches.append([m, n, computed, t])
        counts.append(mismatches)
    with (args.output / "scores.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(HEADER)
        for key in METRICS:
            for method in [MR, "Opus 4.8 Loop", *FULL, *[q.replace("†", "") for q in ZERO[1:]]]:
                src = (
                    "19k"
                    if method == MR
                    else "2610.01223v1-T2"
                    if method.startswith("Opus")
                    else "TimeRCD-T1"
                )
                writer.writerow(
                    [key, method, src, *[s.replace("∗", "*") for s in out[key, method]]]
                )
    summary = dict(
        pdf_timercd_sha256=digest(args.timercd),
        pdf_opus_sha256=digest(args.opus),
        mr_source_sha256=digest(args.comparison),
        scores_sha256=digest(args.output / "scores.csv"),
        independent_pdf_parsers=["PyMuPDF", "pdftotext -layout"],
        source_values={
            "TimeRCD_table_1_including_duplicate": 1024,
            "TimeRCD_unique": 960,
            "Opus_table_2": 64,
            "MR_TRACE": 64,
        },
        total_values=1088,
        unranked_asterisk=40,
        table_2_vs_table_7_matches=640,
        opus_vs_timercd_shared_cells_matching=576 - len(diff),
        shared_cells_in_disagreement=len(diff),
        published_rank_discrepancies=dict(zero=counts[0], full=counts[1], opus=counts[2]),
    )
    print(summary)
    (args.output / "verified.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timercd", type=Path, required=True)
    p.add_argument("--opus", type=Path, required=True)
    p.add_argument("--comparison", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    produce(a)
