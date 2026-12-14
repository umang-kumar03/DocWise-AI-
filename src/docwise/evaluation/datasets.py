"""Loaders for the four benchmark datasets in their ORIGINAL formats (no PDFs involved).

  FinQA   – github.com/czyssrs/FinQA  dataset/{train,dev,test}.json
  TAT-QA  – github.com/NExTplusplus/TAT-QA dataset_raw/tatqa_dataset_{train,dev,test_gold}.json
  QASPER  – allenai S3 qasper-{train,dev,test}-v0.3.json
  ChartQA – HF HuggingFaceM4/ChartQA parquet (image, query, label, human_or_machine)

Conversions are minimal and documented: table rows are serialised as "row | header: value" text,
QASPER papers are turned into paragraph lists. Original annotations are kept untouched in `meta`.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from docwise.types import PageContent, ParsedDocument

DEFAULT_ROOT = Path.home() / ".docwise" / "datasets"


def _row_text(header: list[str], row: list[str]) -> str:
    label = row[0] if row else ""
    cells = [f"{h}: {c}" for h, c in zip(header[1:], row[1:]) if str(c).strip()]
    return f"{label} | " + " | ".join(cells) if cells else label


# ----------------------------------------------------------------------------- FinQA
@dataclass
class FactExample:
    qid: str
    question: str
    units: list[str]                  # candidate passages (sentences / table rows)
    unit_ids: list[str]               # dataset ids, e.g. text_3 / table_2
    gold: set[str]
    answer: str
    program: str = ""
    table: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def load_finqa(root: Path, split: str = "dev", n: Optional[int] = None, seed: int = 42) -> list[FactExample]:
    data = json.load(open(Path(root) / "finqa" / f"{split}.json"))
    out = []
    for ex in data:
        texts = ex["pre_text"] + ex["post_text"]
        table = ex["table"]
        header = table[0] if table else []
        units, ids = [], []
        for i, t in enumerate(texts):
            if t.strip() and t.strip() != ".":
                units.append(t); ids.append(f"text_{i}")
        for j, r in enumerate(table):
            if j == 0:
                continue
            units.append(_row_text(header, r)); ids.append(f"table_{j}")
        qa = ex["qa"]
        gold = set(qa.get("gold_inds", {}).keys())
        out.append(FactExample(qid=ex["id"], question=qa["question"], units=units, unit_ids=ids, gold=gold & set(ids),
                               answer=str(qa.get("exe_ans", qa.get("answer", ""))), program=qa.get("program", ""),
                               table=table, meta={"filename": ex.get("filename", ""), "answer_text": qa.get("answer", "")}))
    out = [e for e in out if e.gold]
    if n:
        random.Random(seed).shuffle(out)
        out = out[:n]
    return out


# ----------------------------------------------------------------------------- TAT-QA
def load_tatqa(root: Path, split: str = "dev", n: Optional[int] = None, seed: int = 42) -> list[FactExample]:
    fname = "tatqa_dataset_test_gold.json" if split == "test" else f"tatqa_dataset_{split}.json"
    data = json.load(open(Path(root) / "tatqa" / fname))
    out = []
    for ctx in data:
        table = ctx["table"]["table"]
        header = table[0] if table else []
        units = ["Table: " + " ; ".join(_row_text(header, r) for r in table[1:])]
        ids = ["table"]
        for p in ctx["paragraphs"]:
            units.append(p["text"]); ids.append(f"p{p['order']}")
        for q in ctx["questions"]:
            gold = {f"p{x}" for x in q.get("rel_paragraphs", [])}
            if q.get("answer_from") in ("table", "table-text"):
                gold.add("table")
            ans = q["answer"]
            ans_s = " ".join(map(str, ans)) if isinstance(ans, list) else str(ans)
            out.append(FactExample(qid=q["uid"], question=q["question"], units=units, unit_ids=ids, gold=gold & set(ids),
                                   answer=ans_s, program=q.get("derivation", ""), table=table,
                                   meta={"answer_type": q.get("answer_type"), "answer_from": q.get("answer_from"),
                                         "scale": q.get("scale", "")}))
    out = [e for e in out if e.gold]
    if n:
        random.Random(seed).shuffle(out)
        out = out[:n]
    return out


# ----------------------------------------------------------------------------- QASPER
@dataclass
class QasperQuestion:
    qid: str
    question: str
    evidence: list[str]               # gold evidence paragraphs (first annotator with evidence)
    answerable: Optional[bool]        # True / False / None (annotators disagree)
    answers: list[str]


@dataclass
class QasperPaper:
    paper_id: str
    title: str
    doc: ParsedDocument               # paragraphs as blocks, headings as heading blocks
    paragraphs: list[str]
    questions: list[QasperQuestion]


def _answer_text(a: dict) -> str:
    if a.get("unanswerable"):
        return "unanswerable"
    if a.get("extractive_spans"):
        return " ".join(a["extractive_spans"])
    if a.get("free_form_answer"):
        return a["free_form_answer"]
    if a.get("yes_no") is not None:
        return "yes" if a["yes_no"] else "no"
    return ""


def load_qasper(root: Path, split: str = "dev", n_papers: Optional[int] = None, seed: int = 42) -> list[QasperPaper]:
    data = json.load(open(Path(root) / "qasper" / f"qasper-{split}-v0.3.json"))
    ids = sorted(data)
    if n_papers:
        random.Random(seed).shuffle(ids)
        ids = ids[:n_papers]
    papers = []
    for pid in ids:
        p = data[pid]
        blocks, paras = [], []
        blocks.append({"text": p["title"], "is_heading": True})
        if p.get("abstract"):
            blocks.append({"text": "Abstract", "is_heading": True})
            blocks.append({"text": p["abstract"], "is_heading": False}); paras.append(p["abstract"])
        for sec in p["full_text"]:
            if sec.get("section_name"):
                blocks.append({"text": sec["section_name"][:120], "is_heading": True})
            for para in sec["paragraphs"]:
                if para and para.strip():
                    blocks.append({"text": para, "is_heading": False}); paras.append(para)
        for ft in p.get("figures_and_tables", []):
            cap = ft.get("caption", "")
            if cap:
                blocks.append({"text": cap, "is_heading": False}); paras.append(cap)
        text = "\n\n".join(b["text"] for b in blocks)
        doc = ParsedDocument(doc_id=f"qasper_{pid}", filename=f"{pid}.json", sha256=pid, n_pages=1, size_bytes=len(text),
                             pages=[PageContent(page=1, text=text, blocks=blocks)])
        qs = []
        for qa in p["qas"]:
            answers = qa["answers"]
            flags = [a["answer"]["unanswerable"] for a in answers]
            answerable = None if (any(flags) and not all(flags)) else (not all(flags))
            ev = []
            for a in answers:
                e = [x.replace("FLOAT SELECTED: ", "") for x in a["answer"]["evidence"] if x.strip()]
                if e:
                    ev = e
                    break
            qs.append(QasperQuestion(qid=qa["question_id"], question=qa["question"], evidence=ev,
                                     answerable=answerable, answers=[_answer_text(a["answer"]) for a in answers]))
        papers.append(QasperPaper(paper_id=pid, title=p["title"], doc=doc, paragraphs=paras, questions=qs))
    return papers


_W = re.compile(r"[a-z0-9]+")
_STOP = set("the a an and or of to in on for with by from is are was were be this that we our it as at which".split())


def content_tokens(t: str) -> set[str]:
    return {w for w in _W.findall(t.lower()) if w not in _STOP}


def covers(chunk_text: str, evidence: str, thr: float = 0.6) -> bool:
    """A retrieved chunk covers a gold evidence paragraph if it contains >= thr of its content words."""
    ev = content_tokens(evidence)
    if not ev:
        return False
    return len(ev & content_tokens(chunk_text)) / len(ev) >= thr


# ----------------------------------------------------------------------------- ChartQA
def load_chartqa(root: Path, split: str = "test", n: Optional[int] = None, seed: int = 42):
    import pandas as pd

    files = sorted((Path(root) / "chartqa" / "data").glob(f"{split}-*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["label"] = df["label"].apply(lambda x: x[0] if hasattr(x, "__len__") and not isinstance(x, str) else x)
    if n:
        df = df.sample(n=min(n, len(df)), random_state=seed)
    return df
