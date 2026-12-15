"""Supplementary BM25 smoke checks on historical public files. Counts aren't quality grades."""

import json
import os
import tempfile
from pathlib import Path

os.environ.update(DOCWISE_RETRIEVAL_MODE="bm25", DOCWISE_RERANK="false", DOCWISE_LLM_PROVIDER="mock", DOCWISE_OCR="false")
from docwise.storage.workspace import Workspace
from docwise.pipeline.service import DocWiseService
from docwise.generation.llm import MockLLM

with tempfile.TemporaryDirectory() as root, Path("experiments/routing/supplement.jsonl").open("x") as out:
    for name in ["git", "ml", "lyft", "uber", "biz_01", "bank_01"]:
        p = Path.home() / ".docwise" / "extra" / (name + ".pdf")
        if not p.exists():
            p = Path("data/sample_documents") / p.name
        ws = Workspace(root=Path(root))
        svc = DocWiseService(ws, MockLLM())
        r = ws.add_pdf(p.read_bytes(), p.name)
        questions = ["How many pages does this document contain?", "Identify all charts and figures"]
        if name in ["lyft", "uber"]:
            questions += ["Extract the complete consolidated statements of operations"]
        for i, q in enumerate(questions):
            a = svc.chat(q, [r.doc_id], str(i))
            print(
                json.dumps(
                    dict(
                        doc=name,
                        sha=r.sha256,
                        question=q,
                        index=r.status,
                        page_count=r.n_pages,
                        task=a["task"],
                        status=a["status"],
                        decision=a["retrieval_debug"].get("decision"),
                        cited=sorted({c["page_start"] for c in a["citations"]}),
                        rows=sum(len(t["rows"]) for t in a.get("tables", [])),
                    )
                ),
                file=out,
                flush=True,
            )
