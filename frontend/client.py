"""Frontend client abstraction.

LocalClient  – calls DocWiseService in-process (Streamlit Community Cloud / single-process mode).
ApiClient    – calls the FastAPI backend over HTTP (set DOCWISE_API_URL).
Both expose the same methods so the UI code does not care which mode is active.
"""
from __future__ import annotations

import os
from typing import Optional

from docwise.pipeline.service import DocWiseService, load_experiment_results
from docwise.storage.workspace import Workspace


class LocalClient:
    mode = "local-service"

    def __init__(self, session_id: str):
        self.svc = DocWiseService(Workspace(session_id))

    @property
    def llm_info(self) -> dict:
        return {"provider": self.svc.llm.name, "model": self.svc.llm.model, "live": self.svc.llm.is_live,
                "warning": self.svc.llm_warning}

    def upload(self, data: bytes, filename: str, progress=None) -> dict:
        return self.svc.upload(data, filename, progress)

    def documents(self) -> list[dict]:
        return self.svc.documents()

    def remove(self, doc_id: str) -> bool:
        return self.svc.remove(doc_id)

    def chat(self, message: str, doc_ids: Optional[list[str]], conv_id: str, action: Optional[str] = None) -> dict:
        return self.svc.chat(message, doc_ids, conv_id, action)

    def reset_conversation(self, conv_id: str) -> None:
        self.svc.reset_conversation(conv_id)

    def page_image(self, doc_id: str, page: int) -> bytes:
        return self.svc.page_image(doc_id, page)

    def stats(self) -> dict:
        return self.svc.stats()

    def experiments(self) -> dict:
        return load_experiment_results()


class ApiClient:
    mode = "fastapi"

    def __init__(self, session_id: str, base_url: str):
        import requests

        self.s = requests.Session()
        self.s.headers["X-Workspace-Id"] = session_id
        self.base = base_url.rstrip("/") + "/api/v1"
        self._health = None

    def _r(self, method, path, **kw):
        r = self.s.request(method, self.base + path, timeout=kw.pop("timeout", 180), **kw)
        if r.status_code >= 400:
            try:
                msg = r.json().get("error")
            except ValueError:
                msg = r.text
            raise RuntimeError(f"API error {r.status_code}: {msg}")
        return r

    @property
    def llm_info(self) -> dict:
        if self._health is None:
            self._health = self._r("GET", "/health").json()
        h = self._health
        live = h.get("gemini_key_configured") and h.get("llm_provider") == "gemini"
        return {"provider": h.get("llm_provider"), "model": h.get("llm_model"), "live": live,
                "warning": None if live else "Backend has no Gemini key; offline extractive mode."}

    def upload(self, data: bytes, filename: str, progress=None) -> dict:
        import time

        rec = self._r("POST", "/documents", files=[("files", (filename, data, "application/pdf"))]).json()[0]
        while rec["status"] in ("queued", "processing"):
            if progress:
                progress(rec.get("message") or rec["status"], rec.get("progress", 0))
            time.sleep(1.0)
            rec = self._r("GET", f"/documents/{rec['doc_id']}").json()
        if rec["status"] == "failed":
            raise RuntimeError(rec.get("message") or "processing failed")
        return rec

    def documents(self):
        return self._r("GET", "/documents").json()

    def remove(self, doc_id):
        return self._r("DELETE", f"/documents/{doc_id}").ok

    def chat(self, message, doc_ids, conv_id, action=None):
        return self._r("POST", "/chat", json={"question": message, "doc_ids": doc_ids, "conversation_id": conv_id,
                                              "action": action}).json()

    def reset_conversation(self, conv_id):
        self._r("DELETE", f"/conversations/{conv_id}")

    def page_image(self, doc_id, page):
        return self._r("GET", f"/documents/{doc_id}/pages/{page}/image").content

    def stats(self):
        docs = [d for d in self.documents() if d["status"] == "indexed"]
        return {"documents": len(docs), "pages": sum(d["n_pages"] for d in docs), "chunks": sum(d["n_chunks"] for d in docs),
                "tables": sum(d["n_tables"] for d in docs), "visual_pages": sum(d["n_visual_pages"] for d in docs)}

    def experiments(self):
        return self._r("GET", "/experiments").json()


def make_client(session_id: str):
    url = os.environ.get("DOCWISE_API_URL", "").strip()
    return ApiClient(session_id, url) if url else LocalClient(session_id)
