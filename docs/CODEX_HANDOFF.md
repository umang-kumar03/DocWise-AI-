> This earlier record predates the [live pilot and model validation](live_validation.md).

# Codex handoff — DocWise AI

> **Original project record.** See [cloud validation](cloud_validation.md) for the current test run, extra PDFs, deployment status and remaining limitations.

This file is for the engineer/agent (Codex) who will put the project on GitHub and deploy it.
**Claude did not push anything and did not deploy anything.**

## 1. Credentials needed (none are in the repo)
| Secret | Where | Needed for |
|---|---|---|
| `GEMINI_API_KEY` | `.env` locally; Streamlit Cloud → *Secrets*; GitHub Actions secret if live tests run in CI | live answers, chart analysis, live tests, LLM experiments |
| (none) GitHub / Streamlit credentials | — | Codex uses its own access |

Never commit `.env`. `.gitignore` already excludes it.

## 2. Repository setup
```bash
unzip DocWise_AI_Complete_Project.zip && cd DocWise-AI
git init && git add . && git commit -m "DocWise AI initial import"
# create the GitHub repo (e.g. umang-kumar03/DocWise-AI) and push
```
Large/unredistributable files are **not** in the ZIP: model weights (downloaded on first run from Hugging Face),
benchmark datasets (`scripts/download_datasets.py`), restricted PDFs (`scripts/download_documents.py`).

## 3. Local verification
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q                       # offline suite (mocked LLM); live tests skip without key
export GEMINI_API_KEY=...                 # then:
python scripts/check_gemini.py            # 1 text + 1 image call
python -m pytest -q -m live               # live Gemini tests
streamlit run app.py
uvicorn backend.main:app --port 8000      # optional API
```

## 4. Experiments still NOT RUN (need the key)
```bash
python scripts/download_datasets.py --only chartqa
python scripts/run_benchmarks.py chartqa --split test --n 300
python scripts/run_e2e_eval.py --split dev --judge
python scripts/run_e2e_eval.py --split test --judge
python scripts/run_ablation_study.py multimodal --split test
python scripts/finalize_results.py        # refreshes final_configuration.json, experiment_status.json, plots, evaluation_report.md
```
Then update README "Results" tables and `docs/interview_preparation.md` CV bullets with the new measured numbers only.

## 5. Streamlit Community Cloud deployment (Codex to perform)
- Main file: `app.py`; Python 3.11+ (tested 3.13).
- Secrets: `GEMINI_API_KEY = "..."`.
- `requirements.txt` installs CPU torch from PyPI (large). If build size is an issue, use
  `--extra-index-url https://download.pytorch.org/whl/cpu` with `torch` CPU wheels.
- First request downloads ~0.6 GB of models (MiniLM, BGE if selected, cross-encoder); set `HF_HOME` to a persistent path if available.
- Optional system package for OCR: add `packages.txt` with `tesseract-ocr`.
- Memory: MiniLM + cross-encoder fit in ~1.5 GB RAM; BGE adds ~0.5 GB.

## 6. Known gaps to check after deployment
- `config/model_config.yaml` → `price_input_per_m` / `price_output_per_m` are placeholders; set current Gemini prices.
- `answering.sufficiency_threshold` was calibrated offline with the cross-encoder; re-check on live answers.
- See `docs/limitations.md`.
