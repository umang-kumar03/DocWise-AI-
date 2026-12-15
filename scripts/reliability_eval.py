"""Generate PDF probes independently of DocWise. Score answers with frozen page references."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import unicodedata
from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parents[1] / "experiments/reliability"
DOMAINS = {
    "banking": "dallas cleveland richmond philadelphia chicago minneapolis",
    "government": "fw4 fss4 f4506t f843 f4868",
    "research": "1406.2661 1502.03167 1605.08695 1706.09347 1803.09010 2005.11401",
    "education": "mit03 mit04",
    "technical": "git evals tuning",
    "business": "stargate guardian schibsted",
}
DEV = "dallas cleveland fw4 fss4 1406.2661 1502.03167 mit03 git stargate".split()


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(folder):
    for domain, names in DOMAINS.items():
        for name in names.split():
            path = folder / (name + ".pdf")
            with pymupdf.open(path) as pdf:
                pages = [p.get_text(sort=True) for p in pdf]
            meta = dict(
                doc=name, domain=domain, pages=len(pages), sha256=digest(path), split="dev" if name in DEV else "test"
            )
            probes = []
            if domain == "banking":
                for p, text in enumerate(pages, 1):
                    if "statements of condition" not in text.lower():
                        continue
                    lines = [" ".join(s.split()) for s in text.splitlines()]
                    if "2023 2022" not in lines:
                        continue
                    for label in [
                        "Gold certificates",
                        "Special drawing rights certificates",
                        "Coin",
                        "Loans to depository institutions",
                        "Total assets",
                    ]:
                        for line in lines:
                            match = re.fullmatch(label + r"\s+\$?\s*([\d,]+)\s+\$?\s*([\d,]+)", line, re.I)
                            if match:
                                a, b = [int(n.replace(",", "")) for n in match.groups()]
                                probes.append(("cell", f"What were {label} in 2023?", f"{a:,}", p))
                                if b and len(probes) < 6:
                                    probes.append(
                                        (
                                            "growth",
                                            f"Calculate {label} growth from 2022 to 2023.",
                                            f"{(a - b) / b * 100:.2f}%",
                                            p,
                                        )
                                    )
                                break
                    break
            # Use exact, unique prompts and disjoint completions. No engine output enters references.
            pool = []
            corpus = " ".join(norm(t) for t in pages)
            for p, text in enumerate(pages, 1):
                for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
                    words = norm(sentence).split()
                    if len(words) < 15 or sum(w.isalpha() for w in words[:15]) < 13:
                        continue
                    prefix = " ".join(words[:10])
                    if corpus.count(prefix) == 1:
                        pool.append(("completion", f'What follows "{prefix}"?', " ".join(words[10:14]), p))
            need = 9 - len(probes)
            assert len(pool) >= need, (name, len(pool), need)
            probes.extend(pool[i * len(pool) // need] for i in range(need))
            negative = "What was the lunar shuttle insurance premium in 2089?"
            assert "2089" not in corpus
            probes.append(("absent", negative, "", 0))
            for i, (category, q, ref, page) in enumerate(probes):
                yield dict(meta, id=f"{name}-{i}", category=category, question=q, reference=ref, page=page)


def evaluate(folder, split, mode):
    os.environ.update(
        DOCWISE_RETRIEVAL_MODE=mode, DOCWISE_RERANK=str(mode == "hybrid"), DOCWISE_OCR="false", DOCWISE_LLM_PROVIDER="mock"
    )
    from docwise.generation.llm import MockLLM
    from docwise.pipeline.engine import DocWiseEngine
    from docwise.storage.workspace import Workspace

    rows = [json.loads(s) for s in (OUT / "questions.jsonl").read_text().splitlines()]
    for name in dict.fromkeys(x["doc"] for x in rows if x["split"] == split):
        subset = [x for x in rows if x["doc"] == name]
        path = folder / (name + ".pdf")
        assert digest(path) == subset[0]["sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(root=Path(tmp))
            rec = ws.add_pdf(path.read_bytes(), path.name)
            assert rec.status == "indexed", name
            engine = DocWiseEngine(ws, MockLLM(), use_reranker=mode == "hybrid")
            for row in subset:
                start = time.perf_counter()
                ans = engine.ask(row["question"])
                latency = (time.perf_counter() - start) * 1000
                target = row["page"]
                ranked = list(
                    dict.fromkeys(p for e in ans.evidence for p in range(e.chunk.page_start, e.chunk.page_end + 1))
                )
                rank = ranked.index(target) + 1 if target in ranked else 0
                cited = any(c.page_start <= target <= c.page_end for c in ans.citations)
                ref = row["reference"]
                if row["category"] == "completion":
                    match = " " + ref + " " in " " + norm(ans.answer) + " "
                else:
                    match = bool(re.search(r"(?<![\d.,-])" + re.escape(ref) + r"(?![\d,])", ans.answer))
                answered = ans.status == "answered"
                yield dict(
                    id=row["id"],
                    status=ans.status,
                    rank=rank,
                    cited=cited,
                    hit=bool(target and answered and match),
                    ms=round(latency, 2),
                    retry="retry" in ans.retrieval_debug,
                    decision=ans.retrieval_debug.get("decision", ans.status),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("phase", choices=["generate", "dev", "test"])
    parser.add_argument("--mode", default="bm25", choices=["bm25", "hybrid"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = generate(args.folder) if args.phase == "generate" else evaluate(args.folder, args.phase, args.mode)
    with args.output.open("x") as f:
        for r in data:
            print(json.dumps(r), file=f, flush=True)
