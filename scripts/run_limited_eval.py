"""Resumable BM25 + live Flash-Lite evaluation. No document/answer text in results."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from docwise.generation.llm import GeminiProvider, LLMError
from docwise.evaluation.metrics import token_f1
from docwise.evaluation.judge import judge_faithfulness
from docwise.pipeline.service import DocWiseService
from docwise.storage.workspace import Workspace


class Metered(GeminiProvider):
    def _reserve_attempt(self):
        super()._reserve_attempt()
        with self.ledger.open("a") as f:
            f.write("attempt\n")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-attempts", type=int, required=True)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    ledger = a.output / "attempts.txt"
    used = len(ledger.read_text().splitlines()) if ledger.exists() else 0
    if (a.output / "results.jsonl").exists() and not used:
        sys.exit("Missing attempt ledger for existing results")
    remaining = a.max_attempts - used
    if remaining <= 0:
        sys.exit("Request budget exhausted")
    os.environ.update(
        DOCWISE_SESSION_CALLS=str(remaining),
        DOCWISE_DAILY_CALLS=str(remaining),
        DOCWISE_RETRIEVAL_MODE="bm25",
        DOCWISE_RERANK="false",
        DOCWISE_OCR="false",
    )
    llm = Metered(model="gemini-3.1-flash-lite")
    llm.ledger = ledger
    llm.max_retries = 2
    results = a.output / "results.jsonl"
    done = (
        {(r["question_id"], r["arm"]) for r in map(json.loads, results.read_text().splitlines())}
        if results.exists()
        else set()
    )
    for dataset in ("additional", "realworld_questions"):
        questions = [
            q
            for q in map(json.loads, (ROOT / f"data/evaluation_questions/{dataset}.jsonl").read_text().splitlines())
            if q["split"] == "test"
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(root=Path(tmp), persist=False)
            svc = DocWiseService(ws, llm)
            ids = {}
            for q in questions:
                doc, qid = q["doc_id"], q["question_id"]
                arms = ("adaptive", "text") if q["question_category"] in ("table", "graph") else ("adaptive",)
                for arm in arms:
                    if (qid, arm) in done:
                        continue
                    if llm.attempts >= remaining:
                        sys.exit("Request budget exhausted")
                    if doc not in ids:
                        folder = "extra" if dataset == "additional" else "pdfs"
                        p = Path.home() / ".docwise" / folder / f"{doc}.pdf"
                        if not p.exists():
                            p = ROOT / "data/sample_documents" / p.name
                        ids[doc] = ws.add_pdf(p.read_bytes(), p.name, visual_analyser=None).doc_id
                    svc.engine.acfg["max_visual_pages_per_answer"] = 2 if arm == "adaptive" else 0
                    out = svc.ask(q["question"], [ids[doc]], conv_id=qid + arm)
                    cites = [c for c in out["citations"] if c["doc_id"] == ids[doc]]
                    row = dict(
                        question_id=qid,
                        arm=arm,
                        answerable=q["answerable"],
                        status=out["status"],
                        model=llm.model,
                        images=out["usage"].get("images", 0),
                        answer_input=out["usage"].get("input_tokens"),
                        answer_output=out["usage"].get("output_tokens"),
                        latency_ms=out["timings_ms"].get("total"),
                        citations=len(cites),
                    )
                    if q["answerable"]:
                        row.update(
                            f1=token_f1(out["answer"], q["expected_answer"]) if out["status"] == "answered" else 0,
                            page_hit=any(
                                c["page_start"] <= p <= c["page_end"] for c in cites for p in q["supporting_pages"]
                            ),
                        )
                    if cites and arm == "adaptive" and llm.attempts < remaining:
                        try:
                            row["judge"] = judge_faithfulness(llm, out["answer"], [c["excerpt"] for c in cites])["score"]
                        except (LLMError, ValueError, TypeError, AttributeError):
                            row["judge"] = None
                    row["attempts_to_date"] = used + llm.attempts
                    with results.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(qid, arm, row["status"], row["attempts_to_date"], flush=True)


if __name__ == "__main__":
    run()
