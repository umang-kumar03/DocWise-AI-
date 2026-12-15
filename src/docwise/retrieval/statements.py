"""Strict, single-document fallback for annual statement questions.

Use PDF coordinates, never the reading order of a flattened numeric block.
Decline ambiguous scopes, mismatched columns and conflicting statements.
"""

import re
from decimal import Decimal
from functools import lru_cache

import pymupdf

from docwise.preprocessing.tables import SCALE_WORDS
from docwise.reasoning.claims import SCALES, row_key
from docwise.reasoning.numeric import Operand, calculate
from docwise.types import Chunk, RetrievedChunk

YEAR = r"(?:19|20)\d{2}"
TITLE = re.compile(
    r"(?:consolidated )?(?:statements? of (?:operations|income|condition|financial position)|income statements?|balance sheets?)\b",
    re.I,
)


def intent(query):
    """Parse a closed set of operations over an open set of document row names."""
    q = query.casefold().strip(" .?").replace("’", "'")
    q = re.sub(r"\b(?:fiscal year|fy)\s*(?=\d{4})", "", q)
    years = re.findall(rf"\b{YEAR}\b", q)
    if not years or len(years) > 2:
        return
    q = re.sub(r"^(?:what (?:was|were|is|are)|how much (?:was|were)|calculate|express|give|find|show) ", "", q)
    q = q.removeprefix("the ")
    entity = re.match(r"([\w -]{1,60})'s ", q)
    if entity:
        q = q[entity.end() :]
    q = q.removeprefix("actual ").removeprefix("the ")
    unit = re.search(rf" in ({SCALES})( of dollars)?$", q)
    if unit:
        q = q[: unit.start()]
    operation = ""
    if len(years) == 2:
        period = re.search(rf" (?:from|between|in) {YEAR} (?:to|and) {YEAR}$", q)
        if not period or unit or years[0] == years[1]:
            return
        q = q[: period.start()]
        for term, op in [
            ("growth", "percentage_change"),
            ("percentage change", "percentage_change"),
            ("change", "difference"),
            ("average", "average"),
            ("sum", "sum"),
        ]:
            if q.endswith(" " + term):
                q, operation = q[: -(len(term) + 1)], op
                break
            if q.startswith(term + " "):
                q, operation = re.sub(rf"^{term} (?:(?:in|of) )?", "", q), op
                break
        if not operation:
            return
    else:
        q = re.sub(rf"^{YEAR} | (?:(?:in|for) )?{YEAR}$", "", q)
    if not re.fullmatch(r"[a-z][a-z &,'()/.-]{1,90}", q):
        return
    if re.search(r"\b(?:quarterly|projected|forecast|estimated|expected|predicted)\b", q):
        return
    if re.search(r"\brevenues?\b", q) and row_key(q) != "revenue":
        return
    return row_key(q), years, entity[1] if entity else "", unit[1] if unit else "", operation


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
            heading = " ".join(text.split())[:600]
            title = TITLE.search(heading)
            scale = re.search(rf"\bin ({SCALES})\b", heading, re.I)
            symbols = set(text) & set("$₹€£")
            if not title or not scale or len(symbols) != 1 or re.search(r"\bmonths ended\b", heading, re.I):
                continue
            headers = []
            for line in lines(page):
                if 2 <= len(line) <= 6 and all(re.fullmatch(YEAR, w) for x, w in line):
                    headers = line
                    continue
                if not headers:
                    continue
                cells = [(x, w.lstrip("$₹€£")) for x, w in line if w not in symbols]
                label = " ".join(w for x, w in cells[: -len(headers)])
                metric = row_key(label)
                if (
                    not metric
                    or not label[0].isalpha()
                    or re.search(r"\d|%|per share|shares outstanding|Note ", label, re.I)
                ):
                    continue
                gap = min(b[0] - a[0] for a, b in zip(headers, headers[1:]))
                values = {}
                for (cx, year), (x, raw) in zip(headers, cells[-len(headers) :]):
                    if abs(cx - x) >= gap / 2 or not re.fullmatch(r"(?:-?\d[\d,]*(?:\.\d+)?|\(\d[\d,]*(?:\.\d+)?\))", raw):
                        break
                    values[year] = Decimal(raw.replace(",", "").replace("(", "-").replace(")", ""))
                if len(values) == len(headers):
                    rows.append(
                        (
                            page.number + 1,
                            heading[: title.start()],
                            title[0],
                            label,
                            metric,
                            next(iter(symbols)),
                            scale[1].lower(),
                            values,
                        )
                    )
    return rows


def explicit_rows(document):
    """Read explicit annual columns in non-financial and financial grid tables.

    Keep a scale or currency only when it is actually stated. Reject sparse,
    multi-header and mixed-unit grids rather than inferring hidden cells.
    """
    for page in document.pages:
        for table in page.tables:
            cols = table.header[1:]
            if not cols or not all(re.fullmatch(YEAR, h) for h in cols) or len(set(cols)) != len(cols):
                continue
            scales = re.findall(rf"\b(?:{SCALES})\b", table.units.lower())
            if len(set(scales)) > 1 or (table.units and not scales):
                continue
            for row in table.rows:
                if len(row) != len(cols) + 1 or not row[0] or not row[0][0].isalpha():
                    continue
                cells = [v.strip() for v in row[1:]]
                currency = {c for c in "$₹€£" if c in table.units or all(v.startswith(c) for v in cells)}
                if len(currency) > 1:
                    continue
                symbol = next(iter(currency), "")
                nums = [v.removeprefix(symbol).strip() for v in cells]
                if not all(re.fullmatch(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", n) for n in nums):
                    continue
                values = {y: Decimal(n.replace(",", "")) for y, n in zip(cols, nums)}
                yield (
                    page.page,
                    table.caption,
                    table.caption or table.header[0],
                    row[0],
                    row_key(row[0]),
                    symbol,
                    scales[0] if scales else "",
                    values,
                )


def lookup(ws, ids, spec):
    metric, years, name, target, operation = spec
    selected = ws.indexed_doc_ids() if ids is None else set(ids) & ws.indexed_doc_ids()
    if len(selected) != 1:
        return
    doc = selected.pop()
    rec = ws.records[doc]
    # A document must actually mention this metric. Avoid opening unrelated PDFs.
    labels = [metric]
    if metric in {"net income", "operating income", "revenue"}:
        labels += [
            "net sales",
            "net profit",
            "operating profit",
            "income from operations",
            "net earnings",
            "consolidated sales",
        ]
    if not any(any(label in c.text.casefold() for label in labels) for c in ws.chunks[doc]):
        return
    rows = list(explicit_rows(ws.docs[doc]))
    if not any(r[4] == metric and all(y in r[7] for y in years) for r in rows):
        rows.extend(statement_rows(str(ws.pdf_path(doc)), rec.sha256))
    matches = [
        (p, title, label, currency, scale, values)
        for p, prefix, title, label, kind, currency, scale, values in rows
        if metric == kind
        and all(y in values for y in years)
        and (not name or re.search(rf"\b{re.escape(name)}\b", prefix, re.I))
    ]
    if not matches or len({(c, s, tuple(v[y] for y in years)) for _, _, _, c, s, v in matches}) != 1:
        return
    page, title, label, currency, scale, values = matches[0]
    if target and (currency != "$" or not scale):
        return
    unit = scale.rstrip("s")
    cells = " | ".join(f"{y}: {currency}{values[y]:,} {unit}" for y in years)
    chunk = Chunk(
        f"{doc}:statement:{page}:{metric}",
        doc,
        rec.filename,
        f"{title}\n{label} | {cells}",
        page,
        page,
        "table",
        section=title,
    )
    calc = None
    if len(years) == 2:
        if operation == "percentage_change" and values[years[0]] <= 0:
            return
        ops = [Operand(f"{label} {y}", float(values[y]), currency + " " + unit, "S1") for y in years]
        result = calculate(operation, ops, evidence={"S1": chunk.text})
        if not result.verified_operands:
            return
        calc = dict(result.to_dict(), used=True)
        if operation == "percentage_change":
            answer = f"{label} growth from {years[0]} to {years[1]} was {result.result:.2f}% [S1]."
        else:
            answer = (
                f"{label} ({operation}, {years[0]} to {years[1]}) was {currency}{result.result:,f}".rstrip("0").rstrip(".")
                + f" {unit} [S1]."
            )
    else:
        year = years[0]
        v = values[year] * int(SCALE_WORDS.get(scale, 1)) / int(SCALE_WORDS.get(target or scale, 1))
        number = f"{v:,f}"
        if "." in number:
            number = number.rstrip("0").rstrip(".")
        answer = f"{label} in {year} was {currency}{number} {(target or unit).rstrip('s')} [S1]."
    return RetrievedChunk(chunk, 1.0, 1), answer.replace("  [S1]", " [S1]"), calc
