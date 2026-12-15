"""Resolve explicit extraction requests against document structure before generation."""

import re
from collections import defaultdict
from dataclasses import replace

from docwise.citations.verify import build_citations
from docwise.reasoning.claims import row_key
from docwise.retrieval.statements import TITLE, YEAR, statement_rows
from docwise.types import Answer, Chunk, RetrievedChunk, TableData

STATEMENT = re.compile(
    TITLE.pattern
    + r"|\b(?:consolidated )?(?:statements? of (?:cash flows?|changes in equity|comprehensive income)|cash flow statements?)\b",
    re.I,
)
SECTION = re.compile(
    r"^(?:show|extract|give|copy|quote|return) (?:me )?(?:the )?(?:complete |full |entire )?(?:section|chapter|part)\s+(?:on )?(.+)",
    re.I,
)
TABLE = re.compile(r"\b(?:tables?|tabulate|matrix|grid|tabular)\b", re.I)
ACTION = re.compile(
    r"\b(?:extract|show|give|present|display|list|provide|create|make|build|return|copy|print|produce|tabulate)\b", re.I
)


def wants_table(q):
    if re.search(r"\b(?:forecast|predict|projected|estimate|calculate|why|explain)\b", q, re.I):
        return False
    return bool(
        (TABLE.search(q) and ACTION.search(q))
        or (STATEMENT.search(q) and re.search(r"\b(?:extract|complete|entire|full|display|show)\b", q, re.I))
        or (
            len(re.findall(YEAR, q)) >= 2
            and re.search(r",|\band\b", q, re.I)
            and ACTION.search(q)
            and not re.search(r"growth|average|change|difference|sum", q, re.I)
        )
    )


def key(s):
    s = re.sub(r"\bconsolidated\b", "", s, flags=re.I)
    s = re.sub(r"\b(?:cash flow statements?|statements? of cash flows?)\b", "cash flow statement", s, flags=re.I)
    return re.sub(r"\b(?:income statements?|statements? of (?:operations|income))\b", "income statement", row_key(s))


def evidence(doc, doc_id, page, text, ident, table=None):
    chunk = Chunk(
        f"{doc_id}:source:{ident}", doc_id, doc.filename, text, page, page, "table" if table else "text", table_id=table
    )
    return RetrievedChunk(chunk, 1, 1)


def finish(a, mode, missing):
    ids = [f"S{i}" for i in range(1, len(a.evidence) + 1)]
    a.citations = build_citations(a.evidence, ids)
    a.retrieval_debug.update(
        mode=mode, decision="partial" if missing else "answered", partial=bool(missing), missing=missing
    )
    a.status = "answered"
    if missing:
        a.warnings.append("Partial result. Unavailable or ambiguous: " + ", ".join(missing))
    return a


def section(a, doc, d, title):
    wanted = row_key(title)
    stream = []
    for page in doc.pages:
        entries = [(b.get("bbox", (0, i))[1], b) for i, b in enumerate(page.blocks)]
        for t in page.tables:
            entries.append((t.bbox[1] if t.bbox else float("inf"), dict(text=t.to_markdown())))
        if page.tables:
            entries.sort(key=lambda e: e[0])
        for _, block in entries:
            stream.append((page.page, block))
    starts = [i for i, (_, b) in enumerate(stream) if b.get("is_heading") and row_key(b["text"]) == wanted]
    if len(starts) != 1:
        a.answer = "Please specify a unique section heading as printed in the document."
        a.retrieval_debug.update(decision="ambiguous_section" if starts else "section_not_found")
        return a
    start = starts[0]
    size = stream[start][1].get("font_size", 0)
    contents = defaultdict(list)
    for i, (page, b) in enumerate(stream[start:]):
        if i and b.get("is_heading") and b.get("font_size", 0) >= size:
            break
        contents[page].append(b["text"])
    for page, parts in contents.items():
        text = "\n\n".join(parts)
        a.evidence.append(evidence(doc, d, page, text, page))
    a.answer = "\n\n".join(f"{e.chunk.text} [S{i}]" for i, e in enumerate(a.evidence, 1))
    return finish(a, "section", [])


def annual(ws, d):
    groups = defaultdict(list)
    for p, prefix, title, label, metric, symbol, unit, values in statement_rows(str(ws.pdf_path(d)), ws.records[d].sha256):
        groups[p, title, symbol, unit, tuple(values)].append([label] + [f"{v:,}" for v in values.values()])
    for (p, title, symbol, unit, years), rows in groups.items():
        yield TableData(f"{d}:annual:{p}", p, ["Metric", *years], rows, caption=title, units=symbol + " " + unit)


def targets(q):
    years = list(dict.fromkeys(re.findall(rf"\b{YEAR}\b", q)))
    if len(years) == 2 and re.search(r"\d{4}\s*(?:to|through|[-–])\s*\d{4}", q, re.I):
        start, end = map(int, years)
        step = 1 if end >= start else -1
        years = [str(y) for y in range(start, end + step, step)]
    # A trailing format instruction must not discard the preceding metrics.
    q = re.sub(r"\s+(?:as|in) (?:a )?(?:table|tabular format)[?. ]*$", "", q, flags=re.I)
    raw = re.sub(
        r"^.*?\b(?:table|matrix|grid|tabulate)\b\s*(?:of|with|for|showing|containing|listing|including)?\s*",
        "",
        q,
        flags=re.I,
    )
    raw = re.sub(r"^(?:show|give|list|provide|extract|display)\s+(?:me )?(?:the )?", "", raw, flags=re.I)
    raw = re.split(
        r"\s+(?:in|for|from|over|across|between|during)\s+(?:(?:the|fiscal|years?|fy)\s*)*\d{4}|\s+in (?:a )?tab",
        raw,
        flags=re.I,
    )[0]
    raw = re.sub(r"^(?:the |of |for )+", "", raw, flags=re.I)
    parts = [x.strip(" .?") for x in re.split(r"[,;]|\band\b", raw, flags=re.I) if x.strip(" .?")]
    return years, parts


def positions(table, parts):
    labels = defaultdict(list)
    for i, row in enumerate(table.rows):
        if row:
            labels[row_key(row[0])].append(i)
    return [labels[row_key(s)][0] if len(labels[row_key(s)]) == 1 else None for s in parts]


def project(t, parts, years):
    """Copy source coordinates only. Missing cells never become zero."""
    rows = positions(t, parts) if parts else list(range(len(t.rows)))
    cols = [t.header.index(y) if t.header.count(y) == 1 else None for y in years] if years else list(range(1, len(t.header)))
    result = []
    missing = []
    checked = 0
    for n, r in enumerate(rows):
        original = t.rows[r] if r is not None else []
        label = original[0] if original else parts[n]
        row = [label]
        for j, c in enumerate(cols):
            value = original[c] if c is not None and c < len(original) else ""
            if not value.strip():
                missing.append(label + " / " + (years or t.header[1:])[j])
                value = "Unavailable"
            else:
                checked += 1
            row.append(value)
        result.append(row)
    return (
        dict(
            table_id=t.table_id,
            page=t.page,
            caption=t.caption,
            units=t.units,
            header=[t.header[0], *years] if years else t.header,
            rows=result,
        ),
        missing,
        checked,
    )


def headers(table):
    """Expand only an unambiguous two-level spanning header in a copy."""
    if not table.rows or not table.header or not any(not h for h in table.header[1:]):
        return table
    child = table.rows[0]
    # PyMuPDF sometimes promotes a nearby spanning caption to an external
    # header. Require a matching caption and a complete, distinct header row.
    if (
        table.header[0]
        and table.caption.endswith(table.header[0])
        and not any(table.header[1:])
        and len(child) == len(table.header)
        and len(set(child)) == len(child)
        and len(table.rows) > 1
        and all(child)
        and child[0][0].isalpha()
        and (
            all(re.fullmatch(YEAR, x) for x in child[1:])
            or all(re.fullmatch(r"[a-zA-Z][a-zA-Z /%().-]*", x) for x in child[1:])
        )
    ):
        return replace(table, header=child, rows=table.rows[1:])
    if len(child) != len(table.header) or child[0] or not all(child[1:]):
        return table
    if not all(re.fullmatch(YEAR, x) or re.fullmatch(r"[A-Za-z][A-Za-z ./%-]*", x) for x in child[1:]):
        return table
    parent = ""
    combined = [table.header[0]]
    for group, field in zip(table.header[1:], child[1:]):
        parent = group or parent
        if not parent:
            return table
        combined.append(parent + " / " + field)
    return replace(table, header=combined, rows=table.rows[1:])


def dimension_terms(text):
    """Reusable caption vocabulary. Require both metric and grouping terms."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    result = set()
    for name, group in [
        ("revenue", {"sales", "revenue", "revenues", "turnover"}),
        ("product", {"products", "product", "goods"}),
        ("region", {"geographic", "geographical", "geography", "region", "regions", "territory"}),
        ("category", {"category", "categories", "class", "classes", "type", "types"}),
        ("segment", {"segments", "segment", "division", "divisions"}),
        ("enrollment", {"enrolment", "enrollment", "admissions"}),
        ("expenses", {"costs", "expenses", "expenditure"}),
    ]:
        if group & words:
            result.add(name)
    if len(result) > 2:
        result.discard("category")
    return result


def borderless(ws, d, query, years):
    """Find repeated aligned number columns beneath a matching topical heading."""
    import pymupdf

    from docwise.reasoning.claims import SCALES
    from docwise.retrieval.statements import lines

    terms = dimension_terms(query)
    if len(terms) < 2 or not hasattr(ws, "pdf_path"):
        return
    with pymupdf.open(ws.pdf_path(d)) as pdf:
        for p in pdf:
            if not terms <= dimension_terms(p.get_text()):
                continue
            ordered = list(lines(p))
            for i, line in enumerate(ordered):
                columns = [(x, w) for x, w in line if re.fullmatch(YEAR, w)]
                if not 2 <= len(columns) <= 8 or len(set(w for _, w in columns)) != len(columns):
                    continue
                context = " ".join(w for prior in ordered[max(0, i - 7) : i + 1] for _, w in prior)
                if not terms <= dimension_terms(context):
                    continue
                gap = min(y - x for (x, _), (y, _) in zip(columns, columns[1:]))
                rows = []
                symbols = set()
                for data in ordered[i + 1 : i + 65]:
                    cells = [(x, w) for x, w in data if w not in "$€£₹"]
                    label = " ".join(w for _, w in cells[: -len(columns)])
                    numeric = cells[-len(columns) :]
                    if (
                        label
                        and re.search(r"[a-zA-Z]", label)
                        and all(
                            abs(x - center) < gap * 0.48 and re.fullmatch(r"[$€£₹]?[-(]?[\d,]+(?:\.\d+)?[)%]?|[—–-]", w)
                            for (x, w), (center, _) in zip(numeric, columns)
                        )
                    ):
                        rows.append([label] + [w for _, w in numeric])
                        symbols.update(set("".join(w for _, w in data)) & set("$€£₹"))
                    elif rows:
                        break
                if len(rows) >= 2 and len(symbols) <= 1:
                    unit = re.search(rf"\bin (?:{SCALES})\b", context, re.I)
                    yield TableData(
                        f"{d}:aligned:{p.number}:{i}",
                        p.number + 1,
                        ["Category"] + [w for _, w in columns],
                        rows,
                        caption=context[-260:],
                        units=" ".join([*symbols, unit[0] if unit else ""]).strip(),
                    )


def growth_column(data):
    """Use chronological order even when the displayed periods run backwards."""
    from docwise.reasoning.claims import amounts

    header = data["header"]
    if len(header) != 3 or not all(re.fullmatch(YEAR, h) for h in header[1:]):
        return ["Growth requires two distinct annual columns"]
    start, end = sorted([1, 2], key=lambda i: header[i])
    if header[start] == header[end]:
        return ["Duplicate periods"]
    header.append(f"Growth {header[start]}–{header[end]} (%)")
    missing = []
    for row in data["rows"]:
        left, right = [list(amounts(row[k])) for k in (start, end)]
        if (
            len(left) == len(right) == 1
            and left[0].value > 0
            and not left[0].percent
            and not right[0].percent
            and left[0].currency == right[0].currency
            and all(re.fullmatch(r"[$€£₹]?[-(]?[\d,]+(?:\.\d+)?\)?", row[k]) for k in (start, end))
        ):
            row.append(f"{(right[0].value - left[0].value) * 100 / left[0].value:.2f}%")
        else:
            missing.append(row[0] + " growth")
            row.append("Unavailable")
    return missing


def extract(ws, selected, q):
    sec = SECTION.match(q)
    if not sec and not wants_table(q):
        return
    if len(selected) != 1:
        return Answer(
            q,
            "Please select one indexed document for this extraction.",
            "insufficient_evidence",
            retrieval_debug={"decision": "ambiguous_selection"},
        )
    d = next(iter(selected))
    doc = ws.docs[d]
    a = Answer(
        q,
        "No unique matching structure was found. Specify its heading or row labels.",
        "insufficient_evidence",
        task="qa" if sec else "tables",
    )
    if sec:
        return section(a, doc, d, sec[1])
    derived = bool(re.search(r"\b(?:growth|percentage change)\b", q, re.I))
    request = (
        re.sub(
            r"(?:,? (?:and|with|including|plus) (?:a )?(?:percentage change|growth)(?: column)?)[.?! ]*$", "", q, flags=re.I
        )
        if derived
        else q
    )
    years, parts = targets(request)
    title = STATEMENT.search(q)
    if title:
        if re.search(r"\b(?:complete|entire|full)\b", q, re.I):
            years = []
        parts = []
    if not title and not parts and not years:
        return
    candidates = [headers(t) for page in doc.pages for t in page.tables if len(t.header) > 1 and t.rows]

    context = {page.page: " ".join(b["text"] for b in page.blocks if b.get("is_heading")) for page in doc.pages}
    # The first lines carry stronger title evidence than a reference in a note.
    titles = {page.page: {key(line) for line in page.text.splitlines()[:10]} for page in doc.pages} if title else {}
    terms = dimension_terms(q)

    def score(t):
        title_hit = bool(title and key(title[0]) in key(t.caption))
        heading = context.get(t.page, "")
        if title and not title_hit and not (key(title[0]) in key(heading) and len(t.rows) >= 3):
            return 0
        rows = sum(x is not None for x in positions(t, parts))
        name = bool(parts and key(" ".join(parts)) and key(" ".join(parts)) in key(t.caption))
        topic = len(terms) >= 2 and terms <= dimension_terms(t.caption + " " + " ".join(t.header))
        if not (rows or title or name or topic):
            return 0
        year_hits = sum(y in t.header for y in years)
        strength = 0
        if title:
            strength += 6 * int(key(title[0]) in titles.get(t.page, set()))
            strength += 4 * int(key(title[0]) in key(heading))
            if key(t.caption) == key(title[0]):
                strength += 3
            # Penalize parse artifacts where numeric data displaced the header.
            if any(h in {"$", "€", "£", "₹"} for h in t.header):
                strength -= 4
            strength += 3 * int(bool(t.units)) + 2 * int(any(re.fullmatch(YEAR, h) for h in t.header))
            strength += min(3, len(t.rows) // 5)
            if re.search(r"see |refer to|index of|contents", t.caption, re.I):
                strength -= 6
        return max(0, 10 * (rows + int(title_hit or name or topic)) + year_hits + strength)

    ranked = [(score(t), t) for t in candidates]
    covered = bool(parts) and all(
        any(positions(t, [label])[0] is not None and all(y in t.header for y in years) for t in candidates)
        for label in parts
    )
    if (title and hasattr(ws, "pdf_path")) or (
        not covered
        and years
        and not title
        and (not ranked or max(s for s, _ in ranked) < 10 * max(1, len(parts)) + len(years))
    ):
        a.retrieval_debug["retry"] = "coordinate_rows"
        ranked.extend((score(t), t) for t in annual(ws, d))
    if not any(s for s, _ in ranked) and len(terms) >= 2:
        a.retrieval_debug["retry"] = "borderless"
        ranked.extend((score(t), t) for t in borderless(ws, d, q, years))
    a.retrieval_debug["table_candidates"] = [
        dict(page=t.page, score=s, rows=len(t.rows), table_id=t.table_id) for s, t in ranked if s
    ]
    top = max((s for s, _ in ranked), default=0)
    hits = [t for s, t in ranked if s == top and s]
    if not hits and title:
        # Only a page with a heading AND multiple aligned numeric rows can
        # qualify. An index entry or narrative mention never qualifies.
        pages = []
        for page in doc.pages:
            text = page.text
            if not any(key(line) == key(title[0]) for line in text.splitlines()[:8]):
                continue
            if len(re.findall(r"(?m)^[^\n]*[a-zA-Z][^\n]*\d[\d,.]*\s+[$₹€£ ]*\d[\d,.]*", text)) >= 3:
                pages.append(page)
        if len(pages) == 1:
            page = pages[0]
            a.evidence = [evidence(doc, d, page.page, page.text, page.page)]
            a.answer = page.text + " [S1]"
            return finish(a, "statement_page", ["Column alignment could not be certified. See the cited page."])
    if not hits:
        a.retrieval_debug["decision"] = "structure_not_found"
        return a
    hits = list({(tuple(t.header), t.units, tuple(tuple(row) for row in t.rows)): t for t in reversed(hits)}.values())
    first = min(hits, key=lambda t: t.page)
    group = [first]
    for t in candidates:
        prev = group[-1]
        if (
            t.page == prev.page + 1
            and prev.caption
            and t.caption.startswith(prev.caption)
            and re.search("continu(?:ed|ation)", t.caption, re.I)
            and t.header == prev.header
            and t.units == prev.units
        ):
            group.append(t)
    if len(parts) > 1:
        owners = [
            [
                t
                for score_value, t in ranked
                if score_value and positions(t, [label])[0] is not None and all(y in t.header for y in years)
            ]
            for label in parts
        ]
        if all(len(matches) == 1 for matches in owners):
            group = []
            for matches in owners:
                if matches[0] not in group:
                    group.append(matches[0])
    if any(t not in group for t in hits):
        a.answer = "Multiple tables match. Please specify a more precise caption."
        a.retrieval_debug["decision"] = "ambiguous_table"
        return a
    missing = []
    checked = 0
    active = parts if any(i is not None for t in group for i in positions(t, parts)) else []
    if active and len(group) > 1:
        # A continuation must not silently duplicate or shadow another row.
        owners = [[t for t in group if positions(t, [label])[0] is not None] for label in active]
        missing.extend(label for label, matches in zip(active, owners) if len(matches) != 1)
    for t in group:
        use = active
        if active and len(group) > 1:
            use = [label for label, matches in zip(active, owners) if matches == [t]]
            if not use:
                continue
        data, gaps, count = project(t, use, years)
        if not count:
            continue
        checked += count
        missing += gaps
        if derived:
            missing.extend(growth_column(data))
            a.retrieval_debug["formula"] = "100 × (later − earlier) / earlier"
        data["filename"] = doc.filename
        a.tables.append(data)
        a.evidence.append(
            evidence(doc, d, t.page, t.caption + "\n" + t.units + "\n" + t.to_markdown(), t.table_id, t.table_id)
        )
    if not checked:
        a.retrieval_debug["decision"] = "insufficient_document_evidence"
        return a
    if len(a.tables) > 1 and active and len({(tuple(t["header"]), t["units"]) for t in a.tables}) == 1:
        rows = [[*row, f"[S{i}]"] for i, t in enumerate(a.tables, 1) for row in t["rows"]]
        a.tables = [
            dict(
                a.tables[0], page=None, caption="Combined source rows", rows=rows, header=[*a.tables[0]["header"], "Source"]
            )
        ]
    if ":aligned:" in first.table_id:
        missing.append("Only the contiguous coordinate-aligned rows are shown")
    if ":annual:" in first.table_id and title:
        missing.append("Only aligned annual rows could be verified. Check the original statement for notes and other rows.")
    if title and ":annual:" in first.table_id:
        # Keep qualifications and rows that do not fit annual numeric columns
        # accessible with the projection, without certifying them as cells.
        a.retrieval_debug["source_page"] = first.page
    a.retrieval_debug.update(verified_cells=checked)
    a.answer = "\n\n".join(f"{t['caption']} {t['units']} [S{i}]" for i, t in enumerate(a.tables, 1))
    if len(a.tables) < len(a.evidence):
        a.answer = "Combined source rows " + " ".join(f"[S{i}]" for i in range(1, len(a.evidence) + 1))
    a.answer = f"Copied {checked} cells from the source. " + a.answer
    if derived:
        a.answer += "\n\nGrowth uses 100 × (later − earlier) / earlier."
    if a.retrieval_debug.get("source_page"):
        original = next((p.text for p in doc.pages if p.page == first.page), "")
        if original:
            a.answer += "\n\nSource page text, including surrounding qualifications [S1]\n\n" + original
    return finish(a, "structured_table", missing)


def validate_markdown(text, evidence, docs):
    """Validate numeric Markdown grids by source ID, row and column, not number membership.

    Return None for prose or purely descriptive comparisons. Do not infer a
    transposed grid, a missing source, or a cross-document join.
    """
    from docwise.citations.verify import CITE_RE, concept_words
    from docwise.reasoning.claims import amounts

    heading = None
    checked = 0
    previous = None

    def plain(cell):
        return CITE_RE.sub("", cell).strip(" *")

    for line in text.splitlines():
        if line.count("|") < 2:
            heading = previous = None
            continue
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", x) for x in cells):
            heading = previous
            continue
        previous = cells
        if heading is None:
            continue
        for j, cell in enumerate(cells[1:], 1):
            numbers = list(amounts(plain(cell)))
            if not plain(cell) or plain(cell).lower() in {"see", "—", "unavailable", "not provided"}:
                continue
            if j >= len(heading):
                return False
            refs = CITE_RE.findall(cell) or CITE_RE.findall(line)
            if not refs:
                return False
            matched = False
            for ref in refs:
                idx = int(ref[1:]) - 1
                if not 0 <= idx < len(evidence):
                    return False
                c = evidence[idx].chunk
                # A generated comparison may cite prose rather than a grid.
                # Require a local proposition that binds subject, field, and value.
                if not c.table_id:
                    label = plain(cells[0])
                    field = plain(heading[j])
                    for line in re.split(r"(?<=[.!?])\s+|\n", c.text):
                        tokens = concept_words(line)
                        subject = concept_words(label)
                        field_words = concept_words(field)
                        words = concept_words(plain(cell))
                        bound = label == c.filename or (subject and subject <= tokens)
                        if (
                            bound
                            and (field == c.filename or field_words <= tokens)
                            and words
                            and words <= tokens
                            and all(any(v.supports(n) for v in amounts(line)) for n in numbers)
                        ):
                            matched = True
                            break
                    continue
                if c.doc_id not in docs:
                    continue
                for page in docs[c.doc_id].pages[c.page_start - 1 : c.page_end]:
                    for raw in page.tables:
                        if raw.table_id != c.table_id:
                            continue
                        t = headers(raw)
                        row = positions(t, [plain(cells[0])])[0]
                        col = plain(heading[j])
                        if row is None or not col or t.header.count(col) != 1:
                            continue
                        k = t.header.index(col)
                        if not k or len(t.rows[row]) <= k:
                            continue
                        values = list(amounts(t.rows[row][k]))
                        if plain(cell) == t.rows[row][k].strip() or (
                            len(values) == len(numbers) == 1
                            and values[0].supports(numbers[0])
                            and numbers[0].supports(values[0])
                            and not (concept_words(plain(cell)) - concept_words(t.rows[row][k]))
                        ):
                            matched = True
            if not matched:
                return False
            checked += 1
    return True if checked else None
