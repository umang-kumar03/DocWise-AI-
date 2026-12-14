"""Small holdout for extractive QA. No Gemini or learned models."""
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

import pymupdf
from extra_documents import ROOT, CACHE

sys.path.insert(0, str(ROOT/"src"))
os.environ.update(DOCWISE_RETRIEVAL_MODE="bm25", DOCWISE_RERANK="false", DOCWISE_LLM_PROVIDER="mock")
from docwise.storage.workspace import Workspace
from docwise.pipeline.service import DocWiseService

# Authored from source pages, frozen before evaluating. Answers are substrings.
CASES = [
    ("ml", 5, "What tool shows the hype curve for machine learning?", "Google Trends"),
    ("history", 4, "Which algorithm was originally designed to map routes?", "Nearest Neighbor"),
    ("history", 5, "Who was voted the greatest scientist of the 20th century?", "Alan Turing"),
    ("next", 1, "How many leading research institutions form the consortium?", "15"),
    ("stargate", 1, "How much does the Stargate Project intend to invest?", "$500 billion"),
    ("guardian", 1, "Which media group announced a strategic partnership with OpenAI?", "Guardian Media Group"),
    ("privacy", 1, "Where is data residency being announced for ChatGPT Enterprise?", "Europe"),
    ("git", 1, "Where are Git distributions for Linux available?", "official Git SCM web site"),
    ("ml", 0, "What is the tuition fee in yen?", ""),
    ("history", 0, "What was Alan Turing's postal code?", ""),
    ("next", 0, "What is the consortium's catering budget?", ""),
    ("stargate", 0, "What is the Stargate Project cafeteria menu?", ""),
    ("guardian", 0, "How many parking spaces does the media group rent?", ""),
    ("privacy", 0, "Which airline operates the longest flight?", ""),
    ("git", 0, "What is the CEO's favorite dessert?", ""),
]


def main():
    manifest = {Path(r["filename"]).stem:r for r in csv.DictReader((ROOT/"data/manifests/additional.csv").open())}
    rows, results = [], []
    with tempfile.TemporaryDirectory() as root:
        ws = Workspace(root=Path(root))
        service = DocWiseService(ws)
        ids = {}
        for i,(doc,page,q,gold) in enumerate(CASES):
            p = CACHE / (doc+".pdf")
            if doc not in ids:
                ids[doc] = service.upload(p.read_bytes(), p.name)["doc_id"]
            with pymupdf.open(p) as pdf:
                texts = [" ".join(pg.get_text().split()) for pg in pdf]
            assert not page or gold.lower() in texts[page-1].lower(), doc
            rows.append(dict(question_id=f"extra_{i:02}", doc_id=doc, domain=manifest[doc]["domain"], split="test",
                question=q, expected_answer=gold or "insufficient evidence", answerable=bool(page),
                supporting_pages=[page] if page else [], supporting_evidence=gold,
                question_category="factual" if page else "unanswerable",
                annotation="AI-authored, positive anchor checked automatically, no human verification"))
            out = service.ask(q,[ids[doc]], conv_id=str(i))
            cited = [c for c in out["citations"] if c["doc_id"] == ids[doc]]
            results.append(dict(id=i, status=out["status"], answer_match=bool(page and gold.lower() in out["answer"].lower()),
                page_hit=any(c["page_start"] <= page <= c["page_end"] for c in cited),
                cited_pages=[[c["page_start"],c["page_end"]] for c in cited]))
            print(i,results[-1],flush=True)
        ws.destroy()
    (ROOT/"data/evaluation_questions/additional.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (ROOT/"experiments/results/extra_bm25.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
