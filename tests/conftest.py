"""Shared pytest fixtures.

* Synthetic PDFs are generated on the fly (tests/fixtures/make_synthetic_pdfs.py).
* ``ScriptedLLM`` is a deterministic, *mocked* LLM that pretends to be live so that code paths for
  calculations, page images and citations are exercised. Passing tests therefore prove the
  pipeline logic, NOT live Gemini behaviour (see tests/integration/test_gemini_live.py).
* Tests marked ``models`` need the pretrained Hugging Face models (downloaded or cached).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT, ROOT / "tests" / "fixtures"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from docwise.generation.llm import LLMResponse, MockLLM  # noqa: E402


def models_available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        for repo in ("sentence-transformers/all-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"):
            if not isinstance(try_to_load_from_cache(repo, "config.json"), str):
                return os.environ.get("DOCWISE_ALLOW_MODEL_DOWNLOAD") == "1"
        return True
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(config, items):
    if models_available():
        return
    skip = pytest.mark.skip(reason="pretrained models not cached (set DOCWISE_ALLOW_MODEL_DOWNLOAD=1 to download)")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def pdfs(tmp_path_factory):
    from make_synthetic_pdfs import build_all

    return build_all(tmp_path_factory.mktemp("pdfs"))


@pytest.fixture()
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCWISE_DATA_DIR", str(tmp_path / "ws"))
    monkeypatch.setenv("DOCWISE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("DOCWISE_LLM_PROVIDER", "mock")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from docwise.config import reset_settings_cache

    reset_settings_cache()
    yield tmp_path
    reset_settings_cache()


class ScriptedLLM(MockLLM):
    """Mock that behaves like a live multimodal LLM: answers from the provided sources with citations,
    plans calculations as JSON, and records how many images it received."""

    name = "scripted-mock"
    model = "scripted-mock"
    is_live = True

    def generate(self, prompt, system="", images=None, json_mode=False, max_output_tokens=None):
        self.calls.append({"prompt": prompt, "system": system, "n_images": len(images or []), "json_mode": json_mode})
        if json_mode and "needs_calculation" in prompt:
            return LLMResponse(text=json.dumps(self._plan(prompt)), model=self.model)
        if json_mode:
            return LLMResponse(text=json.dumps({"has_visual": False, "visuals": []}), model=self.model)
        if prompt.startswith("Rewrite the FOLLOW-UP"):
            prev = re.findall(r"USER: (.+)", prompt)
            fu = re.search(r"FOLLOW-UP: (.+)", prompt).group(1)
            return LLMResponse(text=f"{prev[-1] if prev else ''} {fu}".strip(), model=self.model)
        if "Summarise this part" in prompt or "Combine these partial summaries" in prompt:
            body = re.sub(r"<[^>]+>", "", prompt)
            sent = [s for s in re.split(r"(?<=[.])\s", body) if len(s) > 40][:3]
            return LLMResponse(text="- " + "\n- ".join(s.strip() for s in sent), model=self.model)
        text = MockLLM._extractive(prompt).replace("[Offline extractive mode – no LLM] Most relevant evidence: ", "")
        m = re.search(r"Calculation: (.+)", prompt)
        if m:
            text = f"Using the verified calculation: {m.group(1)}. " + text
        if "Compare the selected documents" in prompt:
            ids = re.findall(r'<source id="(S\d+)" doc="([^"]+)"', prompt)
            seen = {}
            for sid, doc in ids:
                seen.setdefault(doc, sid)
            text = "| Document | Evidence |\n|---|---|\n" + "\n".join(f"| {d} | see [{s}] |" for d, s in seen.items())
        return LLMResponse(text=text, model=self.model, images_sent=len(images or []), input_tokens=100, output_tokens=50)

    @staticmethod
    def _plan(prompt: str) -> dict:
        # find "Rs 100 crore in 2022 and Rs 240 crore in 2025" style evidence
        m = re.search(r'<source id="(S\d+)"[^>]*>\n(?:(?!</source>).)*?Rs (\d+) crore in (\d{4}) and Rs (\d+) crore in (\d{4})',
                      prompt, re.S)
        if not m:
            return {"needs_calculation": False}
        sid, v1, y1, v2, y2 = m.groups()
        return {"needs_calculation": True, "operation": "percentage_change",
                "operands": [{"label": f"Revenue {y1}", "value": float(v1), "unit": "crore", "source_id": sid},
                             {"label": f"Revenue {y2}", "value": float(v2), "unit": "crore", "source_id": sid}]}


@pytest.fixture()
def scripted_llm():
    return ScriptedLLM()


class HashEmbedder:
    """Tiny deterministic bag-of-words embedder for unit tests (no model download)."""

    key = "hash"
    model_id = "hash-embedder"
    dim = 256
    max_seq_length = 512

    def _vec(self, t):
        import numpy as np

        v = np.zeros(self.dim, dtype="float32")
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[hash(w) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_passages(self, texts, batch_size=32):
        import numpy as np

        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), "float32")

    encode_queries = encode_passages


@pytest.fixture()
def hash_embedder():
    return HashEmbedder()
