"""Replay the short-document subset of archived questions, with no external calls."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.update(DOCWISE_RETRIEVAL_MODE="bm25", DOCWISE_RERANK="false", DOCWISE_OCR="false")
from docwise.evaluation.metrics import token_f1
from docwise.generation.llm import MockLLM
from docwise.pipeline.service import DocWiseService
from docwise.storage.workspace import Workspace

ROOT = Path(__file__).resolve().parents[1]


def replay():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Workspace(root=Path(tmp))
        service = DocWiseService(ws, MockLLM())
        ids = {}
        for q in map(json.loads, (ROOT / "data/evaluation_questions/realworld_questions.jsonl").read_text().splitlines()):
            names = q["doc_id"].split(",")
            if not set(names) <= set("res_01 res_02 res_03 res_04 res_05 edu_01 edu_02 gen_01 biz_03".split()):
                continue
            for name in names:
                if name in ids:
                    continue
                f = ROOT / "data/sample_documents" / (name + ".pdf")
                if not f.exists():
                    f = Path.home() / ".docwise/pdfs" / f.name
                rec = ws.add_pdf(f.read_bytes(), f.name)
                assert rec.status == "indexed"
                ids[name] = rec.doc_id
            action = {"graph": "graph", "comparison": "compare", "summarization": "summarize"}.get(
                q["question_category"], "qa"
            )
            start = time.perf_counter()
            a = service.chat(q["question"], [ids[n] for n in names], q["question_id"], action=action)
            hit = any(c["page_start"] <= p <= c["page_end"] for c in a["citations"] for p in q["supporting_pages"])
            yield dict(
                id=q["question_id"],
                doc=q["doc_id"],
                kind=q["question_category"],
                split=q["split"],
                answerable=q["answerable"],
                status=a["status"],
                ms=round(1000 * (time.perf_counter() - start), 2),
                cited=hit if q["supporting_pages"] else None,
                documents_cited=len({c["doc_id"] for c in a["citations"]}),
                f1=token_f1(a["answer"], q["expected_answer"]) if q["answerable"] and a["status"] == "answered" else 0,
            )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        for row in replay():
            print(json.dumps(row), file=f, flush=True)
