"""Replay archived questions and separate new routing probes on identical cached indexes."""

import json
import os
import re
import sys
import time
from hashlib import sha256
from pathlib import Path

import pymupdf

os.environ.update(DOCWISE_LLM_PROVIDER="mock", DOCWISE_RETRIEVAL_MODE="hybrid", DOCWISE_RERANK="true", DOCWISE_OCR="true")
root = Path("experiments/routing")


def freeze(folder):
    seen = set()
    for r in map(json.loads, open("experiments/structure/freeze.jsonl")):
        yield r
        name = r["doc"]
        if name in seen:
            continue
        seen.add(name)
        path = folder / (name + ".pdf")
        assert sha256(path.read_bytes()).hexdigest() == r["sha"]
        with pymupdf.open(path) as pdf:
            pages = [p.number + 1 for p in pdf if re.search(r"(?im)^\s*(?:fig(?:ure)?\.?|chart)\s*\d+\s*[.:]", p.get_text())]
            n = len(pdf)

        def extra(kind, q, ref, page):
            return dict(r, kind=kind, q=q, ref=ref, page=page)

        i = len(seen)
        yield extra(
            "metadata",
            [
                "How many pages are in this file?",
                "List the document names and page counts in a table.",
                "Is document mein kitne pages hain?",
            ][i % 3],
            [str(n)],
            1,
        )
        yield extra(
            "summary_route",
            [
                "Is file ka saar batao",
                "इस दस्तावेज़ का सारांश बताइए",
                "Mujhe is report ki summary Hindi mein do",
                "Is PDF ko short mein samjhao",
            ][i % 4],
            [],
            1,
        )
        if pages:
            yield extra("inventory", "List the figures and their page numbers in a table.", pages, pages[0])
        else:
            yield extra("false_premise", "Why did the lunar observatory cancel its scheduled launch?", [], 0)


def run(cache, shard):
    from docwise.generation.llm import MockLLM
    from docwise.pipeline.service import DocWiseService
    from docwise.storage.workspace import Workspace

    ws = Workspace(root=cache, session_id=f"replay{shard:03}")
    svc = DocWiseService(ws, MockLLM())
    ids = {Path(r.filename).stem: d for d, r in ws.records.items()}
    for j, r in enumerate(map(json.loads, open(root / "questions.jsonl"))):
        n = r["doc"]
        if n not in ids:
            continue
        assert ws.records[ids[n]].sha256 == r["sha"]
        keys = [ids[n]]
        if r["kind"] == "comparison":
            keys.append(ids["grid" + str(int(n[-1]) ^ 1)])
        start = time.perf_counter()
        a = svc.chat(r["q"], keys, str(j))
        ms = round(1000 * (time.perf_counter() - start), 2)
        pages = [c["page_start"] for c in a["citations"]]
        rank = next(
            (
                i
                for i, e in enumerate(a.get("evidence", []), 1)
                if int(re.findall(r"\d+", e["page"])[0]) <= r["page"] <= int(re.findall(r"\d+", e["page"])[-1])
            ),
            0,
        )
        cited = any(c["page_start"] <= r["page"] <= c["page_end"] for c in a["citations"])
        rows = [row for t in a.get("tables", []) for row in t["rows"]]

        def norm(s):
            return " ".join(re.findall(r"\w+", s.casefold()))

        kind = r["kind"]
        ref = r["ref"]
        cells = []
        ok = a["status"] == "answered"
        if kind == "table":
            cells = [
                i < len(rows) and k + 1 < len(rows[i]) and rows[i][k + 1].replace(",", "").strip() == v.replace(",", "")
                for i, g in enumerate(ref)
                for k, v in enumerate(g)
            ]
            ok &= all(cells)
        elif kind == "inventory":
            ok &= set(ref) <= set(pages) and bool(rows)
        elif kind == "metadata":
            ok &= any(ref[0] in row for row in rows)
        elif kind == "summary_route":
            ok &= a["task"] == "summarize" and bool(pages)
        elif not r["page"]:
            ok = a["status"] == "insufficient_evidence"
        else:
            ok &= all(norm(x) in norm(a["answer"]) for x in ref)
        if kind == "comparison":
            ok &= len({c["doc_id"] for c in a["citations"]}) == 2
        yield dict(
            id=j,
            doc=n,
            kind=kind,
            split=r["split"],
            domain=r["domain"],
            task=a["task"],
            status=a["status"],
            match=ok,
            cited=cited,
            rank=rank,
            cells=sum(cells),
            total=len(cells),
            ms=ms,
            pages=sorted(set(pages)),
            decision=a.get("retrieval_debug", {}).get("decision"),
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    items = freeze(Path(sys.argv[2])) if mode == "questions" else run(Path(sys.argv[2]), int(sys.argv[3]))
    with (root / (mode + ("" if mode == "questions" else sys.argv[3]) + ".jsonl")).open("x") as out:
        for row in items:
            print(json.dumps(row), file=out, flush=True)
