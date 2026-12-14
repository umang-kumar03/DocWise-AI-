"""End-to-end answer evaluation with the configured LLM (Gemini). NEEDS GEMINI_API_KEY.

Runs the production DocWiseService on the real-world evaluation questions and records:
EM / token-F1 / numeric match vs expected answers, citation page accuracy, unanswerable
refusal rate, faithfulness (LLM judge, optional), latency and token cost.

  python scripts/run_e2e_eval.py --split test --judge
  python scripts/run_e2e_eval.py --split dev --mock   # pipeline dry-run with offline mock; output goes to /tmp, NOT a result
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from docwise.evaluation import metrics as M  # noqa: E402
from docwise.generation.llm import MockLLM, get_llm  # noqa: E402
from docwise.pipeline.service import DocWiseService  # noqa: E402
from docwise.storage.workspace import Workspace  # noqa: E402

QFILE = ROOT / "data" / "evaluation_questions" / "realworld_questions.jsonl"
MANIFEST = ROOT / "data" / "manifests" / "real_world_pdfs.csv"
RES = ROOT / "experiments" / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--pdf-dir", default=str(Path.home() / ".docwise" / "pdfs"))
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.mock:
        llm, out_dir = MockLLM(), Path(tempfile.mkdtemp())
    else:
        try:
            llm = get_llm("gemini")
        except Exception as e:
            sys.exit(f"NOT RUN: {e}. Set GEMINI_API_KEY and re-run: python scripts/run_e2e_eval.py --split {a.split} --judge")
        out_dir = RES
    qs = [json.loads(l) for l in open(QFILE)]
    qs = [q for q in qs if q["split"] == a.split][: a.limit]
    if not qs:
        sys.exit("No questions selected")
    if a.limit and not a.mock:
        out_dir = Path(tempfile.mkdtemp(prefix="docwise-smoke-"))
    # Size this isolated evaluation workspace to avoid applying the browser upload count to an entire split.
    from docwise.config import get_settings
    doc_count = len({x for q in qs for x in q["doc_id"].split(",")})
    app = get_settings()["app"]
    app["max_files_per_session"] = max(doc_count, app["max_files_per_session"])
    workspace = tempfile.TemporaryDirectory()
    svc = DocWiseService(Workspace(root=workspace.name, persist=False), llm=llm)
    ids = {}
    for d in sorted({x for q in qs for x in q["doc_id"].split(",")}):
        p = Path(a.pdf_dir) / f"{d}.pdf"
        if not p.exists():
            p = ROOT / "data" / "sample_documents" / f"{d}.pdf"
        ids[d] = svc.upload(p.read_bytes(), p.name)["doc_id"]
    rows = []
    for q in qs:
        t = time.perf_counter()
        out = svc.ask(q["question"], [ids[d] for d in q["doc_id"].split(",")], conv_id=q["question_id"])
        lat = (time.perf_counter() - t) * 1000
        pages = {p for c in out["citations"] for p in range(c["page_start"], c["page_end"] + 1)}
        refused = out["status"] == "insufficient_evidence"
        row = {"question_id": q["question_id"], "answerable": q["answerable"], "category": q["question_category"],
               "status": out["status"], "refused": refused, "latency_ms": round(lat),
               "input_tokens": out["usage"].get("input_tokens", 0), "output_tokens": out["usage"].get("output_tokens", 0),
               "cost_usd": out["usage"].get("est_cost_usd", 0.0), "answer": out["answer"][:2000]}
        if q["answerable"] and q["expected_answer"]:
            row.update(em=M.exact_match(out["answer"], q["expected_answer"]), f1=M.token_f1(out["answer"], q["expected_answer"]),
                       numeric=float(M.numeric_match(out["answer"], q["expected_answer"])) if M.to_float(q["expected_answer"]) is not None else None,
                       citation_page_hit=float(bool(pages & set(q["supporting_pages"]))) if q["supporting_pages"] else None)
        if a.judge and out["status"] == "answered" and llm.is_live:
            from docwise.evaluation.judge import judge_faithfulness
            row.update({f"judge_{k}": v for k, v in judge_faithfulness(llm, out["answer"], [e["text"] for e in out["evidence"]]).items()})
        rows.append(row)
        print(q["question_id"], out["status"], f"{lat:.0f} ms")
    df = pd.DataFrame(rows)
    ans, un = df[df.answerable], df[~df.answerable]
    summary = {"status": "PARTIAL" if (df.status == "error").any() or a.limit else "RUN",
               "errors": int((df.status == "error").sum()), "split": a.split, "n": len(df), "llm": f"{llm.name}:{llm.model}", "mock": a.mock,
               "answered_rate_on_answerable": float((ans.status == "answered").mean()) if len(ans) else None,
               "refusal_rate_on_unanswerable": float(un.refused.mean()) if len(un) else None,
               "token_f1": float(ans.f1.mean()) if "f1" in ans else None,
               "citation_page_hit": float(ans.citation_page_hit.dropna().mean()) if "citation_page_hit" in ans else None,
               "faithfulness_judge": float(df.judge_score.mean()) if "judge_score" in df else None,
               "latency_ms_p50": float(df.latency_ms.median()), "answer_generation_cost_usd": float(df.cost_usd.sum()) if df.cost_usd.notna().all() else None,
               "date": dt.datetime.now().isoformat(timespec="seconds"),
               "note": "expected answers are LLM-assisted, anchor-verified, not human-verified"}
    df.to_csv(out_dir / f"e2e_answers_{a.split}__per_query.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    (out_dir / f"e2e_answers_{a.split}__summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), "\nwritten to", out_dir)


if __name__ == "__main__":
    main()
