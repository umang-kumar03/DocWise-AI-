"""LLM provider interface.

* ``GeminiProvider`` – official ``google-genai`` SDK, multimodal (text + PNG page images),
  retries with exponential back-off, request timeout, token-usage accounting.
* ``MockLLM`` – deterministic offline provider for tests. It can be scripted with canned
  responses; by default it answers *extractively* (copies the best-matching evidence sentence
  and cites it). It is NOT a language model and its outputs must never be reported as
  Gemini results.

Add a new provider by subclassing ``LLMProvider`` and registering it in ``get_llm``.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from docwise.config import get_settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLMUnavailable(LLMError):
    """No API key / SDK – the caller should degrade gracefully."""


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    latency_ms: float = 0.0
    images_sent: int = 0
    raw: dict = field(default_factory=dict)

    def json(self) -> dict:
        """Parse a JSON object from the response (tolerates ```json fences)."""
        t = self.text.strip()
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            raise LLMError("model did not return JSON")
        return json.loads(m.group(0))


class LLMProvider:
    name = "base"
    model = ""
    is_live = False

    def generate(self, prompt: str, system: str = "", images: Optional[list[bytes]] = None,
                 json_mode: bool = False, max_output_tokens: Optional[int] = None) -> LLMResponse:
        raise NotImplementedError

    def estimate_cost(self, resp: LLMResponse) -> Optional[float]:
        cfg = get_settings()["llm"]
        if cfg.get("price_input_per_m") is None or cfg.get("price_output_per_m") is None:
            return None
        return (resp.input_tokens * cfg.get("price_input_per_m", 0) + resp.output_tokens * cfg.get("price_output_per_m", 0)) / 1e6


_usage_lock = threading.Lock()
_daily_usage = {}


class GeminiProvider(LLMProvider):
    def _reserve_attempt(self):
        """Count retries too. Process-local limits complement provider-side quotas."""
        today = datetime.now(timezone.utc).date()
        with _usage_lock:
            if today not in _daily_usage:
                _daily_usage.clear()
                _daily_usage[today] = 0
            if self.attempts >= int(os.getenv("DOCWISE_SESSION_CALLS", "30")):
                raise LLMError("Session Gemini request limit reached.")
            if _daily_usage[today] >= int(os.getenv("DOCWISE_DAILY_CALLS", "100")):
                raise LLMError("Daily Gemini request limit reached.")
            self.attempts += 1
            _daily_usage[today] += 1

    name = "gemini"
    is_live = True

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        s = get_settings()
        cfg = s["llm"]
        key = api_key or s.gemini_api_key
        if not key:
            raise LLMUnavailable("GEMINI_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:  # pragma: no cover
            raise LLMUnavailable("google-genai SDK not installed") from e
        self.attempts = 0
        self._types = types
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(cfg["timeout_s"] * 1000), retry_options=types.HttpRetryOptions(attempts=1)))
        self.model = model or cfg["model_id"]
        self.temperature = cfg.get("temperature", 0.1)
        self.max_output_tokens = cfg.get("max_output_tokens", 2048)
        self.max_retries = cfg.get("max_retries", 3)

    def generate(self, prompt, system="", images=None, json_mode=False, max_output_tokens=None) -> LLMResponse:
        types = self._types
        parts = [types.Part.from_text(text=prompt)]
        for img in images or []:
            parts.append(types.Part.from_bytes(data=img, mime_type="image/png"))
        config = types.GenerateContentConfig(
            system_instruction=system or None, temperature=self.temperature,
            max_output_tokens=max_output_tokens or self.max_output_tokens,
            response_mime_type="application/json" if json_mode else None,
        )
        last: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._reserve_attempt()
            t = time.perf_counter()
            try:
                r = self.client.models.generate_content(model=self.model, contents=[types.Content(role="user", parts=parts)],
                                                        config=config)
                um = getattr(r, "usage_metadata", None)
                return LLMResponse(text=r.text or "", model=self.model, latency_ms=(time.perf_counter() - t) * 1000,
                                   input_tokens=getattr(um, "prompt_token_count", 0) or 0,
                                   output_tokens=getattr(um, "candidates_token_count", 0) or 0,
                                   images_sent=len(images or []))
            except Exception as e:  # noqa: BLE001 - SDK raises several error classes
                last = e
                msg = str(e).lower()
                retriable = any(k in msg for k in ("429", "500", "503", "unavailable", "deadline", "timeout", "resource_exhausted"))
                log.warning("Gemini call failed (attempt %d/%d): %s", attempt, self.max_retries, type(e).__name__)
                if not retriable or attempt == self.max_retries:
                    break
                time.sleep(min(2 ** attempt, 20))
        raise LLMError(f"Gemini request failed ({type(last).__name__}). Check model availability and quota.") from None


class MockLLM(LLMProvider):
    """Deterministic stand-in for tests and offline demos. Clearly labelled in every response."""

    name = "mock"
    model = "mock-extractive"
    is_live = False

    def __init__(self, scripted: Optional[list[str]] = None):
        self.scripted = list(scripted or [])
        self.calls: list[dict] = []

    def generate(self, prompt, system="", images=None, json_mode=False, max_output_tokens=None) -> LLMResponse:
        self.calls.append({"prompt": prompt, "system": system, "n_images": len(images or []), "json_mode": json_mode})
        if self.scripted:
            return LLMResponse(text=self.scripted.pop(0), model=self.model, images_sent=len(images or []))
        if json_mode:
            return LLMResponse(text=json.dumps({"needs_calculation": False}), model=self.model)
        return LLMResponse(text=self._extractive(prompt), model=self.model, images_sent=len(images or []))

    @staticmethod
    def _extractive(prompt: str) -> str:
        q = re.search(r"QUESTION:\s*(.+?)\n", prompt)
        if not q:  # summary / reduce prompts: return leading sentences of the source text, clearly labelled
            body = "\n".join(re.findall(r"<source[^>]*>\n(.*?)\n</source>", prompt, re.S))
            sents = [x.strip().lstrip("-• ").strip() for x in re.split(r"(?<=[.!?])\s+|\n", body)
                     if len(x.strip()) > 40 and not x.strip().startswith("[Offline")]
            if not sents:
                return "The uploaded documents do not contain sufficient information to answer this question reliably."
            return "[Offline extractive mode – no LLM] Leading sentences:\n" + "\n".join(f"- {x[:300]}" for x in sents[:5])
        question = q.group(1)
        qtok = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}
        qtok -= set("what when where which who why how are was were the for and does did from this that with about report document according explain given notes".split())
        best, best_sid, best_score = "", "", 0.0
        for sid, body in re.findall(r"<source id=\"(S\d+)\"[^>]*>\n(.*?)\n</source>", prompt, re.S):
            for sent in re.split(r"(?<=[.!?])\s+|\n", body):
                toks = set(re.findall(r"[a-z0-9]+", sent.lower()))
                score = len(qtok & toks) / (len(qtok) or 1)
                if score > best_score and len(sent) > 20:
                    best, best_sid, best_score = sent.strip(), sid, score
        if not best or best_score < 0.5:
            return "The uploaded documents do not contain sufficient information to answer this question reliably."
        return f"[Offline extractive mode – no LLM] Most relevant evidence: \"{best[:500]}\" [{best_sid}]"


def get_llm(provider: Optional[str] = None) -> LLMProvider:
    s = get_settings()
    provider = provider or s["llm"]["provider"]
    if provider == "mock":
        return MockLLM()
    if provider == "gemini":
        return GeminiProvider()
    raise ValueError(f"unknown LLM provider {provider!r}")


def get_llm_or_fallback() -> tuple[LLMProvider, Optional[str]]:
    """Return (provider, warning). Falls back to the offline extractive mock when Gemini is unavailable."""
    try:
        return get_llm(), None
    except LLMUnavailable as e:
        return MockLLM(), f"Live LLM unavailable ({e}); running in offline extractive mode."
