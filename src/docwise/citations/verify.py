"""Citation extraction and verification.

* Only citation ids that map to an actually retrieved source survive (fake ids are removed and reported).
* Each cited sentence gets a deterministic lexical-support score: the share of its content words
  (numbers included) that occur in the cited source text. Low support is flagged, not hidden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from docwise.preprocessing.tables import table_to_text  # noqa: F401  (re-export convenience)
from docwise.reasoning.claims import MONEY, SCALES, amounts, contextual_source, row_key, semantic
from docwise.types import Citation, RetrievedChunk

CITE_RE = re.compile(r"\[(S\d+)\]")
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = set(
    "the a an and or of to in on for with by from is are was were be been this that these those it its as at "
    "which who what how not no yes than then there their they them also into such can may will would".split()
)


@dataclass
class CitationReport:
    cited_ids: list[str]
    valid_ids: list[str]
    invalid_ids: list[str]
    uncited_sentences: int
    sentence_support: list[dict] = field(default_factory=list)
    uncited_numbers: bool = False

    @property
    def citation_accuracy(self) -> float:
        """Share of citation markers that point to real retrieved sources."""
        n = len(self.cited_ids)
        return (len(self.valid_ids) / n) if n else 0.0

    @property
    def mean_support(self) -> float:
        s = [x["support"] for x in self.sentence_support]
        return sum(s) / len(s) if s else 0.0

    def to_dict(self) -> dict:
        return {
            "uncited_numbers": self.uncited_numbers,
            "cited_ids": self.cited_ids,
            "valid_ids": self.valid_ids,
            "invalid_ids": self.invalid_ids,
            "uncited_sentences": self.uncited_sentences,
            "citation_accuracy": round(self.citation_accuracy, 3),
            "mean_lexical_support": round(self.mean_support, 3),
            "sentence_support": self.sentence_support,
        }


def _content_words(t: str) -> set[str]:
    return {w for w in _WORD.findall(t.lower()) if w not in _STOP and (len(w) > 1 or w.isdigit())}


def _derived(claim, calc, ids):
    if not calc or not calc.get("used") or not calc.get("verified_operands"):
        return False
    if not calc.get("operands") or not all(o["source_id"] in ids for o in calc["operands"]):
        return False
    unit = calc["result_unit"]
    currency = re.search(rf"(?<!\w)(?:{MONEY})(?!\w)", unit, re.I)
    scale = re.search(rf"\b(?:{SCALES}|percent)\b|%", unit, re.I)
    result = next(amounts(f"{currency[0] if currency else ''}{Decimal(str(calc['result'])):f} {scale[0] if scale else ''}"))
    if claim.percent != result.percent or (claim.currency and claim.currency != result.currency):
        return False
    # Only allow rounding to the precision actually displayed.
    return result.value == claim.value or (
        claim.percent
        and claim.value.as_tuple().exponent <= -2
        and round(result.value, -claim.value.as_tuple().exponent) == claim.value
    )


def bind_formula(text, calculation, evidence):
    """Attach operand citations only to an exact copy of our validated equation."""
    calc = calculation or {}
    formula = calc.get("calculation")
    if not formula or not calc.get("used") or not calc.get("verified_operands"):
        return text
    ids = list(dict.fromkeys(o["source_id"] for o in calc["operands"]))
    valid = {f"S{i}" for i in range(1, len(evidence) + 1)}
    if not ids or not valid.issuperset(ids):
        return text
    markers = " ".join(f"[{sid}]" for sid in ids)
    return re.sub(r"(?<![\d.])" + re.escape(formula) + r"(?=[.!?](?:\s|$)|$)", lambda m: f"{m[0]} {markers}", text)


def concept_words(text):
    """Small, symmetric paraphrase classes. Preserve qualifiers and negation."""
    text = text.lower()
    for pattern, term in (
        (r"\b(?:commenced|began|started)\b", "start"),
        (r"\b(?:completed|finished|concluded)\b", "finish"),
        (r"\b(?:administered|conducted|carried out)\b", "conduct"),
        (r"\b(?:eligibility criteria|eligibility requirements)\b", "eligibility"),
        (r"\b(?:employees|staff members|workers)\b", "employees"),
        (r"\b(?:operating profit|income from operations)\b", "operating income"),
        (r"\b(?:total net sales|consolidated sales|total revenue)\b", "revenue"),
    ):
        text = re.sub(pattern, term, text)
    return _content_words(text)


def verify_citations(answer: str, evidence: list[RetrievedChunk], calculation=None) -> CitationReport:
    valid_map = {f"S{i}": rc for i, rc in enumerate(evidence, 1)}
    cited = CITE_RE.findall(answer)
    uniq = list(dict.fromkeys(cited))
    valid = [c for c in uniq if c in valid_map]
    invalid = [c for c in uniq if c not in valid_map]
    # Bind a marker following sentence punctuation to the preceding claim.
    answer = re.sub(r"([.!?])[ \t]+((?:\[S\d+\][ \t]*)+)", r" \2\1 ", answer)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if _content_words(CITE_RE.sub("", s))]
    support, uncited = [], 0
    uncited_numbers = False
    for s in sentences:
        ids = [c for c in CITE_RE.findall(s) if c in valid_map]
        if s.startswith("#") and not any(amounts(CITE_RE.sub("", s))):
            continue  # table rows / headings
        if not ids:
            uncited += 1
            uncited_numbers |= any(amounts(CITE_RE.sub("", s)))
            continue
        claim = CITE_RE.sub("", s).replace("*", "")
        words = _content_words(claim)
        texts = [valid_map[i].chunk.text for i in ids]
        src = _content_words(" ".join(texts))
        metric = semantic(claim)
        # Match full row names, including labels unknown at development time.
        candidates = [line.split("|")[0].strip() for t in texts for line in t.splitlines() if "|" in line]
        labels = [label for label in candidates if label and re.search(rf"(?<!\w){re.escape(label)}(?!\w)", claim, re.I)]
        if labels:
            metric = row_key(max(labels, key=len))
        if metric and any(semantic(t) == metric for t in texts):
            src.update(_content_words(metric))
        missing, derived = [], []
        years = re.findall(r"\b(?:19|20)\d{2}\b", claim)
        sources = []
        for t in texts:
            if metric:
                t = contextual_source(t, metric, years)
            # Keep dates and figures in the same local proposition when a
            # source mentions multiple periods. Never pool unrelated years.
            if len(years) == 1 and len(set(re.findall(r"\b(?:19|20)\d{2}\b", t))) > 1:
                relevant = []
                for segment in re.split(r"(?<=[.!?])\s+|[;\n]", t):
                    if years[0] not in segment:
                        continue
                    if len(set(re.findall(r"\b(?:19|20)\d{2}\b", segment))) > 1:
                        relevant.extend(
                            part for part in re.split(r"\s+(?:and|versus|vs|to)\s+", segment) if years[0] in part
                        )
                    else:
                        relevant.append(segment)
                t = "\n".join(relevant)
            sources.extend(amounts(t))
        calc = calculation or {}
        equation = calc.get("calculation")
        if (
            equation
            and equation in claim
            and calc.get("used")
            and calc.get("verified_operands")
            and calc.get("operands")
            and all(o["source_id"] in ids for o in calc["operands"])
        ):
            # Operators, constants and unscaled operand literals belong to the
            # exact Python equation. Check every other number independently.
            claim = claim.replace(equation, " ")
            derived.append(equation)
            src.update(_content_words(equation))
        for number in amounts(claim):
            if _derived(number, calculation, ids):
                derived.append(number.raw)
            elif not any(a.supports(number) for a in sources):
                missing.append(number.raw)
        # Keep a unit-independent semantic score separate from lexical overlap.
        # It is diagnostic: a paraphrase alone is not a reason for refusal.
        lexical = len(words & src) / len(words) if words else 0.0
        # Compare concepts independently of how the same amount is formatted.
        # Unit, currency, year and row conflicts are checked separately.
        if not missing and (derived or (metric and any(semantic(t) == metric for t in texts))):
            concepts = {w for w in words if not re.fullmatch(r"[\d.]+", w)}
            if metric:
                concepts.update(_content_words(metric))
            if concepts:
                lexical = max(lexical, len(concepts & src) / len(concepts))
        concepts = concept_words(claim)
        if concepts and not missing:
            lexical = max(lexical, len(concepts & concept_words(" ".join(texts))) / len(concepts))
        conflict = False
        if metric and re.search(r"\b(?:revenue|sales|income|profit|assets)\b", metric):
            conflict = bool(
                any(semantic(t) for t in texts)
                and not any(
                    semantic(line) == metric or row_key(line.split("|")[0]) == metric
                    for t in texts
                    for line in re.split(r"(?<=[.!?])\s+|\n", t)
                )
            )
        support.append(
            {
                "context_conflict": conflict,
                "missing_numbers": missing,
                "verified_results": derived,
                "sentence": s[:200],
                "sources": ids,
                "support": round(lexical, 3),
            }
        )
    return CitationReport(
        cited_ids=uniq,
        valid_ids=valid,
        invalid_ids=invalid,
        uncited_sentences=uncited,
        sentence_support=support,
        uncited_numbers=uncited_numbers,
    )


def strip_invalid_citations(answer: str, report: CitationReport) -> str:
    for bad in report.invalid_ids:
        answer = answer.replace(f"[{bad}]", "")
    return answer


def build_citations(evidence: list[RetrievedChunk], ids: list[str], excerpt_chars: int = 600) -> list[Citation]:
    out = []
    for sid in ids:
        i = int(sid[1:]) - 1
        if not 0 <= i < len(evidence):
            continue
        c = evidence[i].chunk
        out.append(
            Citation(
                source_id=sid,
                doc_id=c.doc_id,
                filename=c.filename,
                page_start=c.page_start,
                page_end=c.page_end,
                content_type=c.content_type,
                excerpt=c.text[:excerpt_chars],
                chunk_id=c.chunk_id,
                image_ref=c.image_ref or (f"page:{c.page_start}"),
                table_markdown=None,
            )
        )
    return out


def supported_subset(text, evidence, calculation):
    """Recover independently cited sentences only. Never rewrite claim text."""
    kept = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not CITE_RE.search(part) or len(part) > 2000:
            continue
        report = verify_citations(part, evidence, calculation)
        if (
            not report.valid_ids
            or report.invalid_ids
            or report.uncited_sentences
            or not report.sentence_support
            or any(r["missing_numbers"] or r["context_conflict"] for r in report.sentence_support)
        ):
            continue
        if all(r["support"] > 0 or r["verified_results"] for r in report.sentence_support):
            kept.append(part)
    # A list introduction can survive even when every item failed validation.
    while kept and CITE_RE.sub("", kept[-1]).rstrip(" *").endswith(":"):
        kept.pop()
    return " ".join(kept)
