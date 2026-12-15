"""Strict, single-document fallback for annual statement questions.

Use PDF coordinates, never the reading order of a flattened numeric block.
Decline ambiguous scopes, mismatched columns and conflicting statements.
"""
import re
from decimal import Decimal
from functools import lru_cache

import pymupdf

from docwise.preprocessing.tables import SCALE_WORDS
from docwise.reasoning.claims import SCALES, semantic
from docwise.reasoning.numeric import Operand, calculate
from docwise.types import Chunk, RetrievedChunk

YEAR = r"(?:19|20)\d{2}"
ROWS = {
    "revenue": r"(?:(?:total|consolidated) )?(?:net sales|revenues?)|consolidated sales",
    "net income": r"net (?:profit|income)",
    "total assets": r"total assets",
}
TITLE = re.compile(r"(?:consolidated )?(?:statements? of (?:operations|income|condition|financial position)|income statements?|balance sheets?)\b", re.I)


def intent(query):
    metric = semantic(query)
    years = re.findall(rf"\b{YEAR}\b", query)
    if not metric or not years:
        return
    q = query.lower().strip(" .?").replace("’", "'")
    name = re.search(r"\b([\w-]+)'s ", q)
    if name:
        q = q.replace(name[0], "", 1)
    growth = "growth" in q
    if growth:
        pattern = rf"(?:calculate |what was (?:the )?)?(?:{ROWS[metric]}) growth from {YEAR} to {YEAR}"
    else:
        pattern = (rf"(?:(?:what (?:was|were|is)|express|give) )?(?:the )?(?:actual )?"
                   rf"(?:{YEAR} )?(?:{ROWS[metric]})(?: (?:in|for) {YEAR})?"
                   rf"(?: in (?:{SCALES})(?: of dollars)?)?")
    if re.fullmatch(pattern, q) and len(years) == 1 + growth:
        scale = re.search(rf" in ({SCALES})\b", q)
        return metric, years, name[1] if name else "", scale[1] if scale else ""


def lines(page):
    line = []
    for x, y, right, bottom, word, *_ in sorted(page.get_text("words"), key=lambda w: w[1]):
        if line and y - top > 3:
            yield sorted(line)
            line = []
        if not line:
            top = y
        line.append(((x + right) / 2, word))
    if line:
        yield sorted(line)


@lru_cache(maxsize=16)
def statement_rows(path, digest):
    rows = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            text = page.get_text()
            heading = text[:600]
            title = TITLE.search(heading)
            scale = re.search(rf"\bin ({SCALES})\b", heading, re.I)
            symbols = set(text) & set("$₹€£")
            if not title or not scale or len(symbols) != 1 or re.search(r'\bmonths ended\b', heading, re.I):
                continue
            headers = []
            for line in lines(page):
                if 2 <= len(line) <= 6 and all(re.fullmatch(YEAR, w) for x, w in line):
                    headers = line
                    continue
                if not headers:
                    continue
                cells = [(x, w.lstrip("$₹€£")) for x, w in line if w not in symbols]
                label = " ".join(w for x, w in cells[:-len(headers)])
                metric = semantic(label)
                if not metric or not re.fullmatch(ROWS[metric], label, re.I):
                    continue
                gap = min(b[0]-a[0] for a,b in zip(headers, headers[1:]))
                values = {}
                for (cx, year), (x, raw) in zip(headers, cells[-len(headers):]):
                    if abs(cx-x) >= gap/2 or not re.fullmatch(r"(?:-?\d[\d,]*(?:\.\d+)?|\(\d[\d,]*(?:\.\d+)?\))", raw):
                        break
                    values[year] = Decimal(raw.replace(",", "").replace("(", "-").replace(")", ""))
                if len(values) == len(headers):
                    rows.append((page.number+1, heading[:title.start()], title[0], label, metric,
                                 next(iter(symbols)), scale[1].lower(), values))
    return rows


def lookup(ws, ids, spec):
    metric, years, name, target = spec
    selected = ws.indexed_doc_ids() if ids is None else set(ids) & ws.indexed_doc_ids()
    if len(selected) != 1:
        return
    doc = selected.pop()
    rec = ws.records[doc]
    rows = statement_rows(str(ws.pdf_path(doc)), rec.sha256)
    matches = [(p, title, label, currency, scale, values)
               for p, prefix, title, label, kind, currency, scale, values in rows
               if metric == kind and all(y in values for y in years)
               and (not name or re.search(rf"\b{re.escape(name)}\b", prefix, re.I))]
    if not matches or len({(c,s,tuple(v[y] for y in years)) for _,_,_,c,s,v in matches}) != 1:
        return
    page, title, label, currency, scale, values = matches[0]
    if target and currency != "$":
        return
    unit = scale.rstrip("s")
    cells = " | ".join(f"{y}: {currency}{values[y]:,} {unit}" for y in years)
    chunk = Chunk(f"{doc}:statement:{page}:{metric}", doc, rec.filename,
                  f"{title}\n{label} | {cells}", page, page, "table", section=title)
    calc = None
    if len(years) == 2:
        if values[years[0]] <= 0:
            return
        ops = [Operand(f"{label} {y}", float(values[y]), currency + " " + unit, "S1") for y in years]
        result = calculate("percentage_change", ops, evidence={"S1": chunk.text})
        if not result.verified_operands:
            return
        calc = dict(result.to_dict(), used=True)
        answer = f"{label} growth from {years[0]} to {years[1]} was {result.result:.2f}% [S1]."
    else:
        year = years[0]
        v = values[year] * int(SCALE_WORDS[scale]) / int(SCALE_WORDS[target or scale])
        number = f"{v:,f}"
        if "." in number:
            number = number.rstrip("0").rstrip(".")
        answer = f"{label} in {year} was {currency}{number} {(target or unit).rstrip('s')} [S1]."
    return RetrievedChunk(chunk, 1.0, 1), answer, calc
