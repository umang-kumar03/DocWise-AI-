"""Frozen, API-free public PDF and generated grid evaluation. Run freeze once."""

import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import pymupdf as fitz

os.environ.update(DOCWISE_LLM_PROVIDER="mock", DOCWISE_RETRIEVAL_MODE="hybrid", DOCWISE_RERANK="true", DOCWISE_OCR="true")
out = Path("experiments/structure")
folder = Path(sys.argv[2])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def grid(i):
    rng = random.Random(i + 6823)
    title = ["Inventory", "Enrolment", "Production", "Emissions", "Shipments", "Population", "Revenue", "Sampling"][i]
    label = ["North", "Central", "South"]
    yrs = [str(rng.randint(1990, 2010) + j * 10) for j in range(3)]
    cells = [[str(rng.randint(1100, 9999)) for _ in yrs] for _ in label]
    name = "grid" + str(i)
    with fitz.open() as pdf:
        p = pdf.new_page()
        p.insert_text((40, 60), title + " statistics", fontsize=17)
        p.insert_text((40, 95), "The regional survey was administered by the Willow Bureau in the spring season.")
        p.insert_text((40, 140), title + " measurements")
        for k in range(5):
            p.draw_line((40, 150 + k * 30), (520, 150 + k * 30))
            p.draw_line((40 + k * 120, 150), (40 + k * 120, 270))
        for a, row in enumerate([["District"] + yrs] + [[l] + c for l, c in zip(label, cells)]):
            for b, v in enumerate(row):
                p.insert_text((48 + 120 * b, 170 + a * 30), v)
        p = pdf.new_page()
        p.insert_text((40, 60), "Figure 1. Regional survey responses by district.")
        for j in range(35):
            p.draw_rect((40 + j * 13, 300 - j * 5, 50 + j * 13, 330), fill=(0, 0.3, 0.7))
        if i == 7:
            pic = pdf[0].get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes()
            p = pdf.new_page()
            p.insert_image(p.rect, stream=pic)
        pdf.save(folder / (name + ".pdf"), no_new_id=True)
    return [
        ("table", f"Show a table of North, Central and South for {', '.join(yrs)}", cells, 1),
        ("section", f'Extract the complete section "{title} statistics"', ["Willow Bureau"], 1),
        ("factual", "Who administered the regional survey?", ["Willow Bureau"], 1),
        (
            "multipart",
            "Who administered the regional survey? In which season was the survey administered?",
            ["Willow Bureau", "spring"],
            1,
        ),
        ("summary", "Summarize the regional survey", ["Willow Bureau"], 1),
        ("visual", "Which figure shows regional survey responses by district?", ["Figure 1"], 2),
        ("comparison", "Compare regional survey administration across documents", ["Willow Bureau"], 1),
        ("ambiguous", "What about it?", [], 0),
        ("unanswerable", "What is the launch date of the lunar observatory?", [], 0),
    ]


def freeze():
    urls = json.load(open(folder.parent / "urls"))
    old = {
        digest(f)
        for d in [Path("data/sample_documents"), Path.home() / ".docwise/pdfs", Path.home() / ".docwise/extra"]
        for f in d.glob("*.pdf")
    }
    for n in sorted(urls) + [f"grid{i}" for i in range(8)]:
        p = folder / (n + ".pdf")
        if n.startswith("grid"):
            probes = grid(int(n[-1]))
            domain = "synthetic"
        else:
            if not p.exists() or digest(p) in old:
                continue
            domain = (
                "government"
                if n.startswith("f")
                else "research"
                if "." in n
                else "education"
                if n.startswith("mit")
                else "banking"
            )
            probes = []
            with fitz.open(p) as pdf:
                for i, page in enumerate(pdf, 1):
                    text = page.get_text(sort=True)
                    if not probes:
                        for b in page.get_text("blocks"):
                            w = norm(b[4]).split()
                            if len(w) > 17 and sum(t.isalpha() for t in w[:15]) >= 14:
                                probes.append(
                                    ("quotation", 'What follows "' + " ".join(w[:10]) + '"?', [" ".join(w[10:14])], i)
                                )
                                break
                    if domain == "banking" and "statements of condition" in text.lower():
                        rows = []
                        for l in text.splitlines():
                            m = re.fullmatch(
                                r"\s*(Gold certificates|Coin|Total assets)\s+\$?\s*([\d,]+)\s+\$?\s*([\d,]+)\s*", l, re.I
                            )
                            if m:
                                rows.append(m.groups())
                        if len(rows) > 1 and re.search(r"2022\s+2021", text):
                            probes.extend(
                                [
                                    ("numerical", f"What were {rows[0][0]} in 2022?", [rows[0][1]], i),
                                    (
                                        "table",
                                        "Show a table of " + ", ".join(r[0] for r in rows) + " for 2022 and 2021",
                                        [r[1:] for r in rows],
                                        i,
                                    ),
                                ]
                            )
                            break
            probes.append(("unanswerable", "What is the launch date of the lunar observatory?", [], 0))
        for kind, q, ref, page in probes:
            yield dict(
                doc=n,
                domain=domain,
                split="dev" if n in ("grid0", "grid1", "boston", "f941", "1312.6114") else "test",
                url=urls.get(n),
                sha=digest(p),
                kind=kind,
                q=q,
                ref=ref,
                page=page,
            )


def run():
    from docwise.generation.llm import MockLLM
    from docwise.pipeline.service import DocWiseService
    from docwise.storage.workspace import Workspace

    with tempfile.TemporaryDirectory() as tmp:
        # Keep each shard below the ten-document session limit.
        bounds = [0, 24, 36, 52, 60, 132]
        shard = int(sys.argv[3])
        ws = Workspace(root=Path(tmp) if len(sys.argv) < 5 else Path(sys.argv[4]), session_id=f"replay{shard:03}")
        svc = DocWiseService(ws, MockLLM())
        ids = {}
        for j, r in enumerate(map(json.loads, open(out / "freeze.jsonl"))):
            if not bounds[shard] <= j < bounds[shard + 1]:
                continue
            n = r["doc"]
            p = folder / (n + ".pdf")
            if n not in ids:
                assert digest(p) == r["sha"]
                ids[n] = ws.add_pdf(p.read_bytes(), p.name).doc_id
            keys = [ids[n]]
            if r["kind"] == "comparison":
                partner = "grid" + str(int(n[-1]) ^ 1)
                if partner not in ids:
                    ids[partner] = ws.add_pdf((folder / (partner + ".pdf")).read_bytes(), partner + ".pdf").doc_id
                keys.append(ids[partner])
            t = time.perf_counter()
            a = svc.chat(r["q"], keys, str(j))
            ms = round((time.perf_counter() - t) * 1000, 2)
            ev = a.get("evidence", [])
            c = a.get("citations", [])
            pg = r["page"]
            rank = next(
                (
                    i
                    for i, e in enumerate(ev, 1)
                    if int(re.findall(r"[0-9]+", e["page"])[0]) <= pg <= int(re.findall(r"[0-9]+", e["page"])[-1])
                ),
                0,
            )
            ref = r["ref"]
            ans = norm(a["answer"])
            cells = []
            if r["kind"] == "table":
                rows = [row for x in a.get("tables", []) for row in x["rows"]]
                for i, gold in enumerate(ref):
                    for k, v in enumerate(gold):
                        cells.append(
                            i < len(rows)
                            and k + 1 < len(rows[i])
                            and re.sub(r"[^0-9]", "", rows[i][k + 1]) == v.replace(",", "")
                        )
                match = all(cells)
            else:
                match = all(norm(x) in ans for x in ref)
            refused = a["status"] == "insufficient_evidence"
            if r["kind"] == "comparison":
                match = match and len({x["doc_id"] for x in c}) == 2
            yield dict(
                id=j,
                doc=n,
                kind=r["kind"],
                split=r["split"],
                domain=r["domain"],
                rank=rank,
                cited=any(x["page_start"] <= pg <= x["page_end"] for x in c),
                match=match and not refused if pg else refused,
                refused=refused,
                cells=sum(cells),
                total=len(cells),
                ms=ms,
                task=a["task"],
                status=a["status"],
                warnings=len(a.get("warnings", [])),
                decision=a.get("retrieval_debug", {}).get("decision"),
                answer=a["answer"][:200],
                pages=[x["page_start"] for x in c],
            )


if __name__ == "__main__":
    suffix = sys.argv[3] if len(sys.argv) > 3 else ""
    with (out / (sys.argv[1] + suffix + ".jsonl")).open("x") as f:
        for item in freeze() if sys.argv[1] == "freeze" else run():
            print(json.dumps(item), file=f, flush=True)
