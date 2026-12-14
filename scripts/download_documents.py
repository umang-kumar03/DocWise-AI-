"""Download the real-world PDF collection listed in data/manifests/real_world_pdfs.csv.

For every document we record: download status, HTTP status, file size, SHA-256 checksum,
page count (via PyMuPDF) and whether the file is a valid PDF. The result is written to
data/manifests/real_world_pdfs_status.csv.

Copyright: only documents marked `redistributable=yes` are copied into
data/sample_documents/ (which ships in the ZIP). All others are kept in the local
download cache (default: ~/.docwise/pdfs) and are NOT redistributed.

Usage:
    python scripts/download_documents.py [--out ~/.docwise/pdfs] [--only fin_01,res_01]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "real_world_pdfs.csv"
STATUS = ROOT / "data" / "manifests" / "real_world_pdfs_status.csv"
SAMPLES = ROOT / "data" / "sample_documents"
UA = "Mozilla/5.0 (X11; Linux x86_64) DocWiseAI-research-downloader/1.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def page_count(path: Path):
    try:
        import pymupdf

        with pymupdf.open(path) as doc:
            return doc.page_count, bool(doc.is_encrypted)
    except Exception:  # noqa: BLE001 - we record failure instead of raising
        return None, None


def download(url: str, dest: Path, retries: int = 3, timeout: int = 120):
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
                return r.status, None
        except Exception as e:  # noqa: BLE001
            last = str(e)
            time.sleep(2 * attempt)
    return None, last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / ".docwise" / "pdfs"))
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    only = {x for x in args.only.split(",") if x}

    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    results = []
    for row in rows:
        if only and row["doc_id"] not in only:
            continue
        dest = out / f"{row['doc_id']}.pdf"
        status, err = (200, None) if dest.exists() and dest.stat().st_size > 0 else download(row["source_url"], dest)
        rec = {k: row[k] for k in ("doc_id", "name", "domain", "split", "license", "redistributable", "source_url")}
        if status and dest.exists():
            with open(dest, "rb") as f:
                is_pdf = f.read(5) == b"%PDF-"
            pages, enc = page_count(dest) if is_pdf else (None, None)
            rec.update(download_status="ok" if is_pdf else "not_a_pdf", http_status=status,
                       size_bytes=dest.stat().st_size, sha256=sha256(dest), page_count=pages,
                       encrypted=enc, error="")
            if is_pdf and row["redistributable"] == "yes":
                shutil.copy(dest, SAMPLES / dest.name)
        else:
            rec.update(download_status="failed", http_status="", size_bytes="", sha256="",
                       page_count="", encrypted="", error=err or "")
        results.append(rec)
        print(f"{rec['doc_id']:8s} {rec['download_status']:10s} pages={rec['page_count']} {rec['error'][:80]}")

    if results:
        with open(STATUS, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print("status written to", STATUS)
    return 0 if all(r["download_status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
