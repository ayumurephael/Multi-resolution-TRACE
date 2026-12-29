"""Independent checks of rendered cells, group rankings, and the MR-TRACE aggregate."""

from collections import Counter
from pathlib import Path
from decimal import Decimal as D, ROUND_HALF_UP
from statistics import mean
import csv, json, hashlib
from bs4 import BeautifulSoup


def test_reports(root):
    def read(p):
        with (root / p).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    header = list(read("scores.csv")[0])[3:]
    assert len(header) == 16
    vals = {(row["metric"], row["method"]): [row[d] for d in header] for row in read("scores.csv")}
    assert len(vals) == 68
    summary = {
        (r["view"], r["metric"], r["method"]): list(map(int, list(r.values())[3:]))
        for r in read("rank_counts.csv")
    }
    assert len(summary) == 4 * (17 + 11 + 8 + 3)
    records = read("per_file.csv")
    assert len(records) == 768
    assert Counter(r["metric_status"] for r in records) == {"all-negative": 6, "scored": 762}
    for name in ("Affiliation-F", "F1-T", "Standard-F1", "VUS-PR"):
        for i, ds in enumerate(header):
            value = (
                mean(
                    D(r[name.replace("F1-T", "F1_T")])
                    for r in records
                    if r["dataset"] == ds and r["metric_status"] == "scored"
                )
                * 100
            )
            assert D(vals[name, "MR-TRACE(ZS)"][i]) == value.quantize(
                D(".01"), rounding=ROUND_HALF_UP
            )
    page = BeautifulSoup((root / "TimeRCD-Table1.html").read_text(encoding="utf8"), "html.parser")
    assert len(page.select("article:not([hidden])")) == 1
    stats = {}
    for group, n in [("all", 17), ("base", 11), ("zero", 8), ("direct", 3)]:
        view = page.select_one("#view-" + group)
        assert len(view.select("td[data-set]")) == 4 * n * 16
        assert len(view.select(".main table tbody")) == 4
        for block, sub in zip(
            view.select(".main table tbody"), view.select("details tbody"), strict=True
        ):
            name = block.select_one("th.met").get_text().split()[0]
            assert int(block.select_one("th.met")["rowspan"]) == n
            block_scores = {}
            for row in block.select("tr"):
                method = (
                    row.select_one("th.model")
                    .get_text()
                    .replace("Time-RCD", "TimeRCD")
                    .replace("†", "")
                )
                assert method not in block_scores
                arr = [c.get_text() for c in row.select("td[data-set]")]
                assert arr == vals[name, method]
                block_scores[method] = arr
            assert len(block_scores) == n
            for m, r1, r2 in zip(block_scores, block.select("tr"), sub.select("tr"), strict=True):
                rc = [0] * 6
                for i, x in enumerate(block_scores[m]):
                    node = r1.select("td[data-set]")[i]
                    if x.endswith("*"):
                        assert node.select_one(".excluded")
                        continue
                    values = sorted(
                        [D(v[i]) for v in block_scores.values() if not v[i].endswith("*")],
                        reverse=True,
                    )
                    pos = values.index(D(x))
                    if pos < 3:
                        assert node.select_one("." + ("first", "second", "third")[pos])
                        rc[(i >= 11) * 3 + pos] += 1
                    else:
                        assert not node.select_one("span")
                assert list(map(int, [c.get_text() for c in r2.select("td")])) == rc
                total = [x + y for x, y in zip(rc[:3], rc[3:])]
                assert total == list(map(int, [c.get_text() for c in r1.select("td.count")]))
                assert summary[group, name, m] == rc + total
        stats[group] = n * 64
    discrepancies = read("paper_disagreements.csv")
    assert len(discrepancies) == 64 and set(r["method"] for r in discrepancies) == {"IForest"}
    for link in page.select("a"):
        url = link["href"]
        if not url.startswith("https://"):
            assert (root / url).is_file(), url
    notes = json.loads((root / "verified.json").read_bytes())
    assert notes["scores_sha256"] == hashlib.sha256((root / "scores.csv").read_bytes()).hexdigest()
    print(
        "PASS",
        stats,
        "cells with group/rank checks, 768 per-file records and 64 IForest discrepancies",
    )


if __name__ == "__main__":
    test_reports(Path(__file__).resolve().parent)
