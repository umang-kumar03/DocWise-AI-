"""Offline retrieval replay. Pass a directory of the six PDFs in docs/grounding.md."""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HYBRID = "--hybrid" in sys.argv
os.environ.update(DOCWISE_RETRIEVAL_MODE="hybrid" if HYBRID else "bm25",
                  DOCWISE_RERANK=str(HYBRID), DOCWISE_OCR="false")
from docwise.generation.llm import MockLLM
from docwise.pipeline.engine import Conversation, DocWiseEngine
from docwise.storage.workspace import Workspace

CASES = {
    "apple": [
        "Calculate revenue growth from 2023 to 2024.",
        "What was Apple's actual revenue in 2035?",
        "What was Apple's total revenue in 2024?",
        "What were Apple's total net sales in 2024?",
        "What was Apple's net income in 2024?",
        "Express Apple's 2024 revenue in billions of dollars.",
    ],
    "bank": ["What were total assets in 2024?"],
    "finance": ["What were total assets in 2024?"],
    "research": ["Which framework is presented to ease the training of deeper networks?"],
    "education": ["How many times does the experiment toss a coin?"],
    "general": ["For a sole proprietor, whose name goes on line 1?"],
}

if __name__ == "__main__":
    for name, questions in CASES.items():
        path = Path(sys.argv[1]) / (name + ".pdf")
        data = path.read_bytes()
        with tempfile.TemporaryDirectory() as root:
            ws = Workspace(root=Path(root))
            rec = ws.add_pdf(data, path.name)
            assert rec.doc_id in ws.indexed_doc_ids()
            engine = DocWiseEngine(ws, MockLLM(), use_reranker=HYBRID)
            history = Conversation()
            for question in questions:
                a = engine.ask(question, conversation=history)
                print(json.dumps(dict(pdf=name, sha256=hashlib.sha256(data).hexdigest(),
                    question=question, status=a.status, answer=a.answer,
                    pages=[[c.page_start,c.page_end] for c in a.citations],
                    retrieved=[r.chunk.page_start for r in a.evidence],
                    decision=a.retrieval_debug.get("decision"), rerank=a.retrieval_debug.get("top_rerank_score"),
                    rewrite=a.retrieval_debug.get("rewritten_query"), warnings=a.warnings)), flush=True)
