"""Independent, URL-only PDF collection. Pin the source revision and validate checksums."""
import csv
import hashlib
import os
from pathlib import Path
import urllib.request

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.getenv("DOCWISE_EXTRA_DIR", Path.home()/".docwise/extra"))
MANIFEST = ROOT/"data/manifests/additional.csv"


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        path = CACHE/r["filename"]
        if not path.exists():
            with urllib.request.urlopen(r["url"], timeout=40) as response:
                data = response.read(50_000_001)
            if len(data) > 50_000_000:
                raise ValueError("PDF too large")
        else:
            data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if r["sha256"] and digest != r["sha256"]:
            raise ValueError(f"Checksum mismatch for {path.name}")
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            r.update(pages=len(pdf), sha256=digest, status="verified")
            print(path.name, len(pdf), pdf[0].get_text()[:280])
        if not path.exists():
            path.write_bytes(data)
    with MANIFEST.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
