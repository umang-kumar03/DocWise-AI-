"""LLM-as-judge for answer faithfulness (requires a live LLM).

The judge sees ONLY the cited evidence and the answer and labels each answer as
supported / partially_supported / unsupported. This is an automatic approximation of
faithfulness, not human verification; report it as such.
"""
from __future__ import annotations

from docwise.generation.llm import LLMProvider

JUDGE_PROMPT = """You are grading whether an ANSWER is supported by EVIDENCE.
Use only the evidence. Return JSON: {{"verdict": "supported"|"partially_supported"|"unsupported", "unsupported_claims": [..]}}

EVIDENCE:
{evidence}

ANSWER:
{answer}
"""

SCORE = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}


def judge_faithfulness(llm: LLMProvider, answer: str, evidence_texts: list[str]) -> dict:
    if not llm.is_live:
        raise RuntimeError("faithfulness judging needs a live LLM (set GEMINI_API_KEY)")
    ev = "\n\n".join(f"[E{i+1}] {t[:1500]}" for i, t in enumerate(evidence_texts[:8]))
    r = llm.generate(JUDGE_PROMPT.format(evidence=ev, answer=answer[:3000]), json_mode=True, max_output_tokens=400)
    data = r.json()
    v = str(data.get("verdict", "unsupported")).lower()
    return {"verdict": v, "score": SCORE.get(v, 0.0), "unsupported_claims": data.get("unsupported_claims", []),
            "judge_input_tokens": r.input_tokens, "judge_output_tokens": r.output_tokens}
