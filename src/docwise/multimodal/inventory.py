"""Build page-grounded indexes without invoking a provider."""

import re

from docwise.citations.verify import build_citations
from docwise.types import Answer, Chunk, RetrievedChunk

CAPTION = re.compile(
    r"(?im)^\s*((?:fig(?:ure)?\.?|chart|graph|diagram|plot|exhibit)\s*(?:[a-z]?\d+(?:[.-]\d+)*[a-z]?|[A-Z]\b)\s*[:.\-–]?[^\n]{0,200})"
)


def figures(doc):
    for p in doc.pages:
        captions = list(dict.fromkeys(x.strip() for x in CAPTION.findall(p.text)))
        if not p.is_visual and not (captions and (p.images or p.n_drawings >= 3)):
            continue
        for caption in captions or [""]:
            yield p, caption


def catalog(ws, ids, task, question):
    a = Answer(question, "", "answered", task=task)
    specific = task == "caption_search"
    if specific:
        from docwise.citations.verify import concept_words

        topic = re.split(r"\b(?:showing|depicting|about|for|of|on|that depicts)\b", question, flags=re.I)[-1]
        terms = concept_words(topic)
        task = "inventory"
    records = []
    for d in sorted(ids):
        doc = ws.docs[d]
        if task == "metadata":
            entries = [(doc.pages[0], str(len(doc.pages)))]
        else:
            entries = list(figures(doc))
        for page, label in entries:
            if specific and (not terms or not terms <= concept_words(label)):
                continue
            sid = f"S{len(records) + 1}"
            if task == "metadata":
                row = [doc.filename, label, str(doc.n_tables), f"[{sid}]"]
            else:
                row = [doc.filename, str(page.page), label or "Uncaptioned visual candidate", f"[{sid}]"]
            records.append(row)
            c = Chunk(
                f"{d}:index:{sid}",
                d,
                doc.filename,
                " | ".join(row[:-1]),
                page.page,
                page.page,
                "visual" if task == "inventory" else "text",
                image_ref=f"page:{page.page}",
            )
            a.evidence.append(RetrievedChunk(c, 1, len(records)))
    if records:
        header = (
            ["Document", "Page", "Figure or candidate", "Source"]
            if task == "inventory"
            else ["Document", "Pages", "Detected tables", "Source"]
        )
        a.tables = [dict(header=header, rows=records, caption="", units="", filename="Selected documents", page=None)]
        a.answer = (
            f"Found {len(records)} visual candidates on {len({(r[0], r[1]) for r in records})} document pages. Images may include non-chart material."
            if task == "inventory"
            else "Document properties from the PDF index."
        )
        if specific:
            a.answer = "\n\n".join(f"{label} — page {page} {sid}" for _, page, label, sid in records)
        a.citations = build_citations(a.evidence, [f"S{i + 1}" for i in range(len(records))])
        a.retrieval_debug.update(mode=task, decision="answered")
    else:
        a.status = "insufficient_evidence"
        a.answer = "No indexed visual candidates were detected." if task == "inventory" else "Select an indexed PDF."
        a.retrieval_debug["decision"] = "no_visual_candidates" if ids else "empty_selection"
    return a


def visual_candidates(ws, selected, query):
    def identifiers(prefix):
        selected = set()
        for group in re.findall(r"\b(?:" + prefix + r")\s*(\d+[a-z]?(?:\s*(?:,|and|&)\s*\d+[a-z]?)*)\b", query, re.I):
            selected.update(re.findall(r"\d+[a-z]?", group.lower()))
        return selected

    pages = identifiers(r"pages?|p\.")
    kinds = r"fig(?:ure)?s?\.?|charts?|diagrams?|graphs?"
    requested = identifiers(kinds)
    matched = set()
    result = []
    for d in sorted(selected):
        doc = ws.docs[d]
        for p, caption in figures(doc):
            if pages and str(p.page) not in pages:
                continue
            if requested:
                label = re.match(r"(?:" + kinds + r")\s*(\d+[a-z]?)\b", caption, re.I)
                if not label or label[1].lower() not in requested:
                    continue
                matched.add(label[1].lower())
            # Keep the legend and wrapped caption in the verification window.
            anchor = p.text.find(caption) if caption else 0
            start = max(0, min(anchor - 950, len(p.text) - 1900))
            end = start + 1900
            if start and not p.text[start - 1].isspace():
                start += len(re.match(r"\S*", p.text[start:])[0])
            context = p.text[start:end]
            if end < len(p.text) and not p.text[end].isspace():
                context = re.sub(r"\S+$", "", context)
            text = "\n".join([caption, p.visual_description or "", context])
            c = Chunk(f"{d}:image:{p.page}", d, doc.filename, text, p.page, p.page, "visual", image_ref=f"page:{p.page}")
            result.append(RetrievedChunk(c, 1, len(result) + 1))
    if requested - matched or pages - {str(e.chunk.page_start) for e in result}:
        return [], True
    return result, bool(pages or requested)
