"""Configuration loading.

Settings come from ``config/settings.yaml`` + ``config/model_config.yaml`` and can be
overridden with environment variables (``DOCWISE_*``). API keys are read ONLY from the
environment (``GEMINI_API_KEY``), never from YAML.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.environ.get("DOCWISE_CONFIG_DIR", PROJECT_ROOT / "config"))

# env var -> (section, key, type)
_ENV_OVERRIDES = {
    "DOCWISE_DATA_DIR": ("app", "data_dir", str),
    "DOCWISE_CACHE_DIR": ("app", "cache_dir", str),
    "DOCWISE_MAX_UPLOAD_MB": ("app", "max_upload_mb", float),
    "DOCWISE_MAX_FILES": ("app", "max_files_per_session", int),
    "DOCWISE_MAX_PAGES": ("app", "max_pages_per_document", int),
    "DOCWISE_EMBEDDING_MODEL": ("retrieval", "embedding_model", str),
    "DOCWISE_RETRIEVAL_MODE": ("retrieval", "mode", str),
    "DOCWISE_RERANK": ("retrieval", "rerank", lambda v: v.lower() in {"1", "true", "yes"}),
    "DOCWISE_CHUNK_STRATEGY": ("chunking", "strategy", str),
    "DOCWISE_CHUNK_SIZE": ("chunking", "chunk_size_tokens", int),
    "DOCWISE_SUFFICIENCY_THRESHOLD": ("answering", "sufficiency_threshold", float),
    "DOCWISE_OCR": ("ingestion", "ocr_enabled", lambda v: v.lower() in {"1", "true", "yes"}),
}


def _load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(dict):
    """A dict with attribute access for sections: ``settings.retrieval['top_k_dense']``."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as e:  # pragma: no cover
            raise AttributeError(item) from e

    @property
    def gemini_api_key(self) -> str | None:
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None

    def path(self, section: str, key: str) -> Path:
        p = Path(os.path.expanduser(str(self[section][key])))
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings(_load_yaml("settings.yaml"))
    s.update(_load_yaml("model_config.yaml"))
    for env, (section, key, cast) in _ENV_OVERRIDES.items():
        if os.environ.get(env):
            s.setdefault(section, {})[key] = cast(os.environ[env])
    if os.environ.get("DOCWISE_LLM_PROVIDER"):
        s["llm"]["provider"] = os.environ["DOCWISE_LLM_PROVIDER"]
    if os.environ.get("DOCWISE_LLM_MODEL"):
        s["llm"]["model_id"] = os.environ["DOCWISE_LLM_MODEL"]
    return s


def reset_settings_cache() -> None:
    get_settings.cache_clear()
