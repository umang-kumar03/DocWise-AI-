"""Download the four benchmark datasets from their official sources into ~/.docwise/datasets
(override with --dest or DOCWISE_DATASETS_DIR). Datasets are NOT bundled in the project ZIP.

  python scripts/download_datasets.py                 # all
  python scripts/download_datasets.py --only finqa tatqa
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

SOURCES = {
    "finqa": [f"https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{s}.json" for s in ("train", "dev", "test")],
    "tatqa": [f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_{s}.json"
              for s in ("train", "dev", "test", "test_gold")],
    "qasper": ["https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
               "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"],
}
LICENSES = {"finqa": "MIT (github.com/czyssrs/FinQA)", "tatqa": "CC BY 4.0 (github.com/NExTplusplus/TAT-QA)",
            "qasper": "CC BY 4.0 (allenai.org/data/qasper)", "chartqa": "GPL-3.0 (github.com/vis-nlp/ChartQA); HF mirror HuggingFaceM4/ChartQA"}


def fetch(url: str, dest: Path) -> Path:
    out = dest / url.rsplit("/", 1)[1]
    if out.exists() and out.stat().st_size > 0:
        print("  exists", out.name)
        return out
    print("  GET", url)
    req = urllib.request.Request(url, headers={"User-Agent": "docwise-dataset-downloader"})
    partial = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(req, timeout=300) as r, open(partial, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
        expected = r.headers.get("Content-Length")
        if not f.tell() or (expected and f.tell() != int(expected)):
            raise IOError("Incomplete download")
    partial.replace(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.environ.get("DOCWISE_DATASETS_DIR", str(Path.home() / ".docwise" / "datasets")))
    ap.add_argument("--only", nargs="+", choices=["finqa", "tatqa", "qasper", "chartqa"])
    a = ap.parse_args()
    root = Path(a.dest)
    failures = []
    for name in a.only or ["finqa", "tatqa", "qasper", "chartqa"]:
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] -> {d}  license: {LICENSES[name]}")
        try:
            if name == "chartqa":
                from huggingface_hub import snapshot_download
                snapshot_download("HuggingFaceM4/ChartQA", repo_type="dataset", local_dir=str(d),
                                  allow_patterns=["data/val-*.parquet", "data/test-*.parquet"])
                for split in ("val", "test"):
                    if not any((d/"data").glob(split+"-*.parquet")):
                        raise FileNotFoundError("Missing ChartQA split")
                continue
            for url in SOURCES[name]:
                f = fetch(url, d)
                if f.suffix == ".tgz":
                    with tarfile.open(f) as t:
                        t.extractall(d, filter="data")
            for f in sorted(d.glob("*.json")):
                print(f"  {f.name}: {f.stat().st_size/1e6:.1f} MB sha256={hashlib.sha256(f.read_bytes()).hexdigest()[:16]}")
        except Exception as e:  # network / proxy problems are reported, not hidden
            failures.append(name)
            print(f"  FAILED: {name} ({type(e).__name__})", file=sys.stderr)
    if failures:
        sys.exit("Incomplete datasets: " + ", ".join(failures))


if __name__ == "__main__":
    main()
