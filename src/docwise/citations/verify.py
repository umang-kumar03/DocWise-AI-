"""Citation extraction and verification.

* Only citation ids that map to an actually retrieved source survive (fake ids are removed and reported).
* Each cited sentence gets a deterministic lexical-support score: the share of its content words
  (numbers included) that occur in the cited source text. Low support is flagged, not hidden.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from docwise.preprocessing.tables import table_to_text  # noqa: F401  (re-export convenience)
from docwise.types import Citation, RetrievedChunk

CITE_RE = re.compile(r"\[(S\d+)\]")
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = set("the a an and or of to in on for with by from is are was were be been this that these those it its as at "
            "which who what how not no yes than then there their they them also into such can may will would".split())


@dataclass
class CitationReport:
    cited_ids: list[str]
    valid_ids: list[str]
    invalid_ids: list[str]
    uncited_sentences: int
    sentence_support: list[dict] = field(default_factory=list)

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
        return {"cited_ids": self.cited_ids, "valid_ids": self.valid_ids, "invalid_ids": self.invalid_ids,
                "uncited_sentences": self.uncited_sentences, "citation_accuracy": round(self.citation_accuracy, 3),
                "mean_lexical_support": round(self.mean_support, 3), "sentence_support": self.sentence_support}


def _content_words(t: str) -> set[str]:
    return {w for w in _WORD.findall(t.lower()) if w not in _STOP and (len(w) > 1 or w.isdigit())}


def verify_citations(answer: str, evidence: list[RetrievedChunk]) -> CitationReport:
    valid_map = {f"S{i}": rc for i, rc in enumerate(evidence, 1)}
    cited = CITE_RE.findall(answer)
    uniq = list(dict.fromkeys(cited))
    valid = [c for c in uniq if c in valid_map]
    invalid = [c for c in uniq if c not in valid_map]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if _content_words(CITE_RE.sub("", s))]
    support, uncited = [], 0
    for s in sentences:
        ids = [c for c in CITE_RE.findall(s) if c in valid_map]
        if s.startswith("#"):
            continue  # table rows / headings
        if not ids:
            uncited += 1
            continue
        words = _content_words(CITE_RE.sub("", s))
        src = set().union(*[_content_words(valid_map[i].chunk.text) for i in ids])
        sup = len(words & src) / len(words) if words else 0.0
        support.append({"missing_numbers": sorted(w for w in words - src if w[0].isdigit()),
                        "sentence": s[:200], "sources": ids, "support": round(sup, 3)})
    return CitationReport(cited_ids=uniq, valid_ids=valid, invalid_ids=invalid, uncited_sentences=uncited,
                          sentence_support=support)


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
        out.append(Citation(source_id=sid, doc_id=c.doc_id, filename=c.filename, page_start=c.page_start,
                            page_end=c.page_end, content_type=c.content_type, excerpt=c.text[:excerpt_chars],
                            chunk_id=c.chunk_id, image_ref=c.image_ref or (f"page:{c.page_start}"),
                            table_markdown=None))
    return out
