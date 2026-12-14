"""Build data/evaluation_questions/realworld_questions.jsonl from the annotated draft.

For every answerable question the ANCHOR phrase (copied verbatim from the document while annotating)
is searched in each page of the downloaded PDF; matching pages become `supporting_pages` and the
surrounding sentence becomes `supporting_evidence`. Questions whose anchor cannot be found are
reported and dropped rather than guessed.

Usage: python scripts/prepare_eval_questions.py [--pdf-dir ~/.docwise/pdfs]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "data" / "evaluation_questions" / "realworld_questions_draft.py"
OUT = ROOT / "data" / "evaluation_questions" / "realworld_questions.jsonl"


def norm(t: str) -> str:
    t = t.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("’", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"\s+", " ", t)
    return t.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", default=str(Path.home() / ".docwise" / "pdfs"))
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("draft", DRAFT)
    draft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(draft)
    manifest = {r["doc_id"]: r for r in csv.DictReader(open(ROOT / "data/manifests/real_world_pdfs.csv"))}
    pages_cache: dict[str, list[str]] = {}
    out, missing = [], []
    for i, (doc_id, q, ans, anchor, cat, answerable) in enumerate(draft.Q, 1):
        m = manifest[doc_id]
        rec = {"question_id": f"rw_{i:03d}", "doc_id": doc_id, "domain": m["domain"], "split": m["split"], "question": q,
               "expected_answer": ans, "question_category": cat, "answerable": answerable,
               "supporting_pages": [], "supporting_evidence": "", "annotation": "LLM-assisted (Claude), anchor-verified pages, not human-verified"}
        if answerable:
            if doc_id not in pages_cache:
                with pymupdf.open(Path(args.pdf_dir) / f"{doc_id}.pdf") as d:
                    pages_cache[doc_id] = [norm(p.get_text()) for p in d]
            a = norm(anchor)
            a2 = a.replace("- ", "")
            hits = [k + 1 for k, t in enumerate(pages_cache[doc_id]) if a in t or a2 in t.replace("- ", "")]
            if not hits:
                missing.append((rec["question_id"], doc_id, anchor))
                continue
            t = pages_cache[doc_id][hits[0] - 1]
            pos = max(t.find(a), 0)
            rec["supporting_pages"] = hits
            rec["supporting_evidence"] = t[max(0, pos - 150): pos + 350]
        out.append(rec)
    for j, (qid, docs, q, cat) in enumerate(draft.MULTI, 1):
        out.append({"question_id": qid, "doc_id": ",".join(docs), "domain": "multi", "split": "multi", "question": q,
                    "expected_answer": "", "question_category": cat, "answerable": True, "supporting_pages": [],
                    "supporting_evidence": "", "annotation": "multi-document; evaluated with LLM only (pending)"})
    with open(OUT, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} questions -> {OUT}")
    for m in missing:
        print("ANCHOR NOT FOUND (dropped):", m)


if __name__ == "__main__":
    main()
