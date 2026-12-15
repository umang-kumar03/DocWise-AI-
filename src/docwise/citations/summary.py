"""Support checks for summary bullets with bounded source excerpts as fallback."""

import re

from docwise.citations.verify import concept_words
from docwise.reasoning.claims import amounts


def supported_summary(text, used):
    # Keep individual claims only where a cited page can be uniquely resolved.
    kept = []
    refs = []
    dropped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        indices = {int(i) for i in re.findall(r"\[p\.\s*(\d+)\]", line)}
        claim = re.sub(r"\[p\.\s*\d+\]", "", line)
        candidates = [rc for rc in used if rc.chunk.page_start in indices]
        if (
            not candidates
            or len({c.chunk.doc_id for c in candidates}) != 1
            or indices != {c.chunk.page_start for c in candidates}
        ):
            dropped += 1
            continue
        words = concept_words(claim)
        matches = []
        for c in candidates:
            source = c.chunk.text
            support = concept_words(source)
            values = list(amounts(source))
            if (
                words
                and len(words & support) / len(words) >= 0.5
                and all(any(v.supports(n) for v in values) for n in amounts(claim))
            ):
                matches.append(c)
        if not matches:
            dropped += 1
            continue
        best = max(matches, key=lambda c: len(words & concept_words(c.chunk.text)))
        refs.append(best)
        kept.append(f"{claim.strip()} [S{len(refs)}]")
    if kept:
        return "\n".join(kept), refs, dropped
    # No verified generated claims. Never present an uncited reduction as verified.
    for rc in used:
        excerpt = next(
            (x.strip() for x in re.split(r"(?<=[.!?])\s+|\n", rc.chunk.text) if 35 <= len(x.strip()) <= 420), None
        )
        if excerpt:
            refs.append(rc)
            kept.append(f"- “{excerpt}” [S{len(refs)}]")
        if len(kept) >= 6:
            break
    return "\n".join(kept), refs, max(dropped, 1)
