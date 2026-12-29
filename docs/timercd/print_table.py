"""Render, inspect and validate the selected full HTML report as one A3 landscape PDF."""

import argparse, subprocess, tempfile
from pathlib import Path
import pymupdf, shutil, re, collections
from render_tables import load


def run(root, exe):
    page = (root / "TimeRCD-Table1.html").resolve()
    with tempfile.TemporaryDirectory(dir=page.parent, ignore_cleanup_errors=True) as pp:
        tmp = Path(pp) / "out.pdf"
        args = [
            exe,
            "--headless",
            "--disable-background-networking",
            "--no-first-run",
            "--disable-sync",
            "--disable-default-apps",
            "--disable-extensions",
            "--disable-gpu",
            "--user-data-dir=" + str(Path(pp) / "browser"),
            "--no-pdf-header-footer",
            "--print-to-pdf=" + str(tmp),
            page.as_uri(),
        ]
        subprocess.run(args, capture_output=True, timeout=40, check=True)
        shutil.copyfile(tmp, page.with_suffix(".pdf"))
    with pymupdf.open(page.with_suffix(".pdf")) as doc:
        print("pages", len(doc))
        for i, report in enumerate(doc):
            print("area", report.rect, "last", report.get_text()[-72:])
            report.get_pixmap(matrix=pymupdf.Matrix(1.28, 1.28)).save(root / f"preview-{i}.png")
        assert len(doc) == 1
        s = doc[0].get_text()
        expect = collections.Counter(v.strip("*") for vs in load(root).values() for v in vs)
        num = collections.Counter(re.findall(r"\d+\.\d{2}", s))
        residue = expect - num
        print("cells found", 1088 - sum(residue.values()), "missing", residue.most_common(4))
        assert not residue
        assert all(
            s.count(m) >= 4 for m in ("MR-TRACE(ZS)", "Opus 4.8 Loop", "Time-RCD", "MovingVar.")
        )
        assert "IForest" in s and "VUS-PR" in s and "3rd" in s
        assert all(report.rect.contains(pymupdf.Rect(w[:4])) for w in doc[0].get_text("words"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser", required=True)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    run(args.root, args.browser)
