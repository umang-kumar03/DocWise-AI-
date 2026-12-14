# data/

- `manifests/real_world_pdfs.csv` — 21 public PDFs: id, name, domain, category, source URL, publisher, date, license,
  redistributable flag, dev/test split. `real_world_pdfs_status.csv` — download status, pages, SHA-256 (written by
  `scripts/download_documents.py`). `optional_unreachable_pdfs.csv` — sources that refused automated download.
- `sample_documents/` — only the redistributable PDFs (US federal government works; World Bank CC BY 3.0 IGO;
  MIT OpenCourseWare CC BY-NC-SA 4.0 — © MIT, used with attribution for non-commercial education).
  arXiv papers and two Reserve-Bank financial statements are URL-only: run `python scripts/download_documents.py`.
- `evaluation_questions/` — 79 real-world evaluation questions (LLM-assisted, anchor-verified, not human-verified),
  plus the draft source used to build them.
- Benchmark datasets are not stored here: `python scripts/download_datasets.py` puts them in `~/.docwise/datasets`.
