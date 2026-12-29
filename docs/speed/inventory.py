"""Map the two VUS-PR fields of the current TSB-AD table to the official per-file CSVs."""

import argparse, csv, html, json, re, statistics, collections, subprocess
from pathlib import Path


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


SUFFIX = {
    "Time-RCD+MAFT (FT)": "TimeRCD_MAFT",
    "TSPulse (ZS)": "TSPulse",
    "TSPulse (FT)": "TSPulse",
    "VERITY-AD": "VERITY",
    "Time-RCD": "Time_RCD",
    "TopoVoid-0.2B-Acoustic": "TopoVoid_02B_Acoustic",
    "DR-kNN": "DRkNN",
    "Syntropic-MP": "Syntropic_MP",
    "KNN-MeanRef": "KNN_MeanRef",
    "TiFAD (ZS)": "TiFAD_ZS",
    "HYDRA (Exact)": "HYDRA_Exact",
}
UNI_COLS = {"PCA", "LOF", "MCD", "OCSVM", "HBOS", "KNN"}
ALIASES = {
    "TimeRCD_MAFT": "Time-RCD+MAFT (FT)",
    "MOMENT_FT": "MOMENT (FT)",
    "MOMENT_ZS": "MOMENT (ZS)",
    "TSPulse_FT": "TSPulse (FT)",
    "TSPulse_ZS": "TSPulse (ZS)",
    "TiFAD_ZS": "TiFAD (ZS)",
    "Syntropic_MP": "Syntropic-MP",
    "Lag_Llama": "Lag-Llama",
    "Time_RCD": "Time-RCD",
    "LagLlama": "Lag-Llama",
}
EXCLUDE = {"CHARM (kNN)", "CHARM (ZS)", "Series2Graph"}


def mapping(checkout, split, method):
    p = "Uni" if split == "U" else "Multi"
    if method.startswith("CHARM "):
        return Path(f"leaderboard_results/CHARM_{p.lower()}_mergedTable_VUS-PR.csv"), (
            "CHARM_ZS" if "ZS" in method else "CHARM_kNN"
        )
    key = SUFFIX.get(method, method)
    specific = Path(f"leaderboard_results/{p}_{key}.csv")
    if (checkout / "benchmark_exp" / specific).exists():
        fields = read_csv(checkout / "benchmark_exp" / specific)[0]
        return specific, "VUS-PR" if "VUS-PR" in fields else method
    other = Path(f"benchmark_eval_results/{p.lower()}_mergedTable_VUS-PR.csv")
    return other, "Sub-" + method if split == "U" and method in UNI_COLS else method


def main(args):
    checkout = args.checkout
    text = (checkout / "docs/static/leaderboard/TSB-AD-updated.html").read_text(encoding="utf8")
    body = re.search(r"<tbody>(.*?)</tbody>", text, re.S).group(1)
    rows = re.findall(r'<tr><td data-sort="([^"]+)">(.*?)</td>(.*?)</tr>', body, re.S)
    official = {
        s: {r["file_name"] for r in read_csv(checkout / f"Datasets/File_List/TSB-AD-{s}-Eva.csv")}
        for s in "UM"
    }
    assert [len(official[s]) for s in "UM"] == [350, 180]
    measured = collections.defaultdict(set)
    for f in args.timing:
        if f.suffix == ".jsonl":
            batch = [json.loads(line) for line in f.read_text(encoding="utf8").splitlines() if line]
        else:
            batch = read_csv(f)
        for r in batch:
            if float(r.get("seconds") or "0") <= 0:
                continue
            m = r["method"]
            k = ALIASES.get(m, m), r["task"]
            measured[k].add(int(r["n"]))
    page = "https://thedatumorg.github.io/TSB-AD/static/leaderboard/TSB-AD-updated.html"
    rev = "4df77fb55fcf71c530e8a91a38840c72f322506d"
    wrapper = f"https://github.com/TheDatumOrg/TSB-AD/blob/{rev}/TSB_AD/model_wrapper.py"
    src = subprocess.check_output(
        ["git", "-C", str(checkout), "show", rev + ":TSB_AD/model_wrapper.py"]
    ).decode("utf8")
    lines = {
        match.group(1): i
        for i, s in enumerate(src.splitlines(), 1)
        if (match := re.search(r"^def run_([A-Za-z0-9_]+)\(", s))
    }
    out = []
    for m, anchor, raw in rows:
        m = html.unescape(m)
        url = re.search(r'href="([^"]+)"', anchor)
        cells = [
            html.unescape(re.sub("<[^>]*>", "", s).strip())
            for s in re.findall(r"<td[^>]*>(.*?)</td>", raw, re.S)
        ]
        assert len(cells) == 8, (m, cells)
        for idx, t in enumerate("UM"):
            reported = cells[idx] != "-"
            targeted = m not in EXCLUDE and reported
            source = column = mean = aligned = count = match = "not reported"
            if reported:
                file, column = mapping(checkout, t, m)
                rawrows = read_csv(checkout / "benchmark_exp" / file)
                source = "benchmark_exp/" + file.as_posix()
                count = len(rawrows)
                valid = {
                    r.get("file", r.get("filename")).removesuffix(".csv") + ".csv": float(r[column])
                    for r in rawrows
                    if r.get("file", r.get("filename")).removesuffix(".csv") + ".csv" in official[t]
                }
                aligned = len(valid)
                if not valid:
                    print("Warning: unmatched names", m, t, file, rawrows[0])
                    continue
                mean = statistics.mean(valid.values())
                match = round(mean, 2) == float(cells[idx])
            done = measured[(m, t)] if targeted else set()
            k = {
                "Lag-Llama": "Lag_Llama",
                "MOMENT (FT)": "MOMENT_FT",
                "MOMENT (ZS)": "MOMENT_ZS",
                "Sub-IForest": "Sub_IForest",
            }.get(m, m)
            if t == "U" and m in UNI_COLS:
                k = "Sub_" + m
            if t == "U" and m == "KMeansAD":
                k = "KMeansAD_U"
            fallback = wrapper + ("#L" + str(lines[k]) if k in lines else "")
            if not url and k not in lines:
                print("fallback unavailable", m, t)
            row = dict(
                method=m,
                task=t,
                listed=int(reported),
                vus_pr=cells[idx],
                eligible=int(targeted),
                link=html.unescape(url.group(1)) if url else fallback,
                link_source="leaderboard" if url else "official wrapper (no individual link)",
                category=cells[2],
                pretrained=cells[3],
                open_weights=cells[4],
                online=cells[5],
                train_split=cells[6],
                code=cells[7],
                csv_source=source,
                csv_metric=column,
                csv_rows=count,
                matched_files=aligned,
                csv_vus_pr=mean,
                rounding_match=match,
                timing_2048="yes"
                if 2048 in done
                else "pending"
                if targeted
                else "excluded"
                if reported
                else "not listed",
                timing_8192="yes"
                if 8192 in done
                else "pending"
                if targeted
                else "excluded"
                if reported
                else "not listed",
                leaderboard=page,
            )
            out.append(row)
    assert len(out) == 2 * len(rows)
    with args.out.open("w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for filt in ["listed", "eligible"]:
        allrows = [r for r in out if r[filt]]
        print(
            filt,
            len(set(r["method"] for r in allrows)),
            "methods",
            len(allrows),
            "splits",
            collections.Counter(r["task"] for r in allrows),
        )
    for t in "UM":
        measured_rows = [r for r in out if r["task"] == t and r["eligible"]]
        print(
            t,
            "needs",
            [
                (r["method"], [k for k in [2048, 8192] if r[f"timing_{k}"] == "pending"])
                for r in measured_rows
                if "pending" in r.values()
            ],
        )
    assert all(
        r["rounding_match"] and r["matched_files"] == len(official[r["task"]])
        for r in out
        if r["listed"]
    )
    print(
        "CSV warnings",
        [
            (
                r["method"],
                r["task"],
                r["vus_pr"],
                r["csv_vus_pr"],
                r["csv_rows"],
                r["matched_files"],
            )
            for r in out
            if r["listed"]
            and (
                not r["rounding_match"]
                or r["matched_files"] != len(official[r["task"]])
                or r["csv_rows"] != r["matched_files"]
            )
        ],
    )
    print(
        "By source",
        collections.Counter((r["task"], r["csv_source"].split("/")[1]) for r in out if r["listed"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--checkout", type=Path, required=True)
    cli.add_argument("--timing", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, default=Path("inventory.csv"))
    main(cli.parse_args())
