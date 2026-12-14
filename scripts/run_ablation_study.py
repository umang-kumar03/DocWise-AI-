"""Ablation studies that need the live LLM (NEEDS GEMINI_API_KEY).

  multimodal : real-world questions whose evidence sits on chart/figure pages, answered
               (a) text-only (max_visual_pages_per_answer=0) vs (b) with page images.
  rerank     : end-to-end answers with vs without the cross-encoder (gate disabled when no reranker).

  python scripts/run_ablation_study.py multimodal --split test
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from docwise.config import get_settings  # noqa: E402
from docwise.evaluation import metrics as M  # noqa: E402
from docwise.generation.llm import get_llm  # noqa: E402
from docwise.pipeline.service import DocWiseService  # noqa: E402
from docwise.storage.workspace import Workspace  # noqa: E402

QFILE = ROOT / "data" / "evaluation_questions" / "realworld_questions.jsonl"
RES = ROOT / "experiments" / "results"


def run(variant: str, qs, llm, pdf_dir: Path, **engine_overrides):
    workspace = tempfile.TemporaryDirectory()
    svc = DocWiseService(Workspace(root=workspace.name, persist=False), llm=llm)
    for k, v in engine_overrides.items():
        if k == "use_reranker":
            svc.engine.use_reranker = v
        else:
            svc.engine.acfg[k] = v
    ids = {}
    for d in sorted({x for q in qs for x in q["doc_id"].split(",")}):
        p = pdf_dir / f"{d}.pdf"
        p = p if p.exists() else ROOT / "data" / "sample_documents" / f"{d}.pdf"
        if variant == "text_only":
            # Exclude image-derived descriptions from the index as well as the answer prompt.
            ids[d] = svc.ws.add_pdf(p.read_bytes(), p.name, visual_analyser=None).doc_id
        else:
            ids[d] = svc.upload(p.read_bytes(), p.name)["doc_id"]
    rows = []
    for q in qs:
        out = svc.ask(q["question"], [ids[d] for d in q["doc_id"].split(",")], conv_id=f"{variant}_{q['question_id']}")
        rows.append({"variant": variant, "question_id": q["question_id"], "status": out["status"],
                     "f1": M.token_f1(out["answer"], q["expected_answer"]) if q["expected_answer"] else None,
                     "numeric": float(M.numeric_match(out["answer"], q["expected_answer"])) if M.to_float(q["expected_answer"]) is not None else None,
                     "images": out["usage"].get("images", 0), "latency_ms": out["timings_ms"].get("total"),
                     "input_tokens": out["usage"].get("input_tokens", 0)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["multimodal", "rerank"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--pdf-dir", default=str(Path.home() / ".docwise" / "pdfs"))
    a = ap.parse_args()
    try:
        llm = get_llm("gemini")
    except Exception as e:
        sys.exit(f"NOT RUN: {e}. Set GEMINI_API_KEY and re-run: python scripts/run_ablation_study.py {a.study} --split {a.split}")
    qs = [json.loads(l) for l in open(QFILE)]
    qs = [q for q in qs if q["split"] == a.split and q["answerable"]]
    if a.study == "multimodal":
        qs = [q for q in qs if q["question_category"] in ("chart", "graph", "visual", "table")] or qs
        rows = run("text_only", qs, llm, Path(a.pdf_dir), max_visual_pages_per_answer=0)
        rows += run("with_images", qs, llm, Path(a.pdf_dir), max_visual_pages_per_answer=get_settings()["answering"]["max_visual_pages_per_answer"])
    else:
        rows = run("no_rerank", qs, llm, Path(a.pdf_dir), use_reranker=False)
        rows += run("rerank", qs, llm, Path(a.pdf_dir), use_reranker=True)
    df = pd.DataFrame(rows)
    name = f"ablation_{a.study}_{a.split}"
    df.to_csv(RES / f"{name}__per_query.csv", index=False)
    summ = df.groupby("variant")[["f1", "numeric", "latency_ms", "input_tokens", "images"]].mean().reset_index()
    summ.to_csv(RES / f"{name}__summary.csv", index=False)
    (RES / f"{name}__meta.json").write_text(json.dumps({"status": "PARTIAL" if (df.status == "error").any() else "RUN", "n_questions": len(qs), "model": llm.model,
                                                         "date": dt.datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(summ)


if __name__ == "__main__":
    main()
