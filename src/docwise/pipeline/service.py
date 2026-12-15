"""Service facade used by BOTH the FastAPI backend and the Streamlit app (local-service mode).

Streamlit Community Cloud mode: Streamlit -> DocWiseService (in-process, no HTTP server needed).
FastAPI mode:                  Streamlit -> ApiClient -> FastAPI -> DocWiseService.
Both paths execute exactly the same core code.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

from docwise.config import PROJECT_ROOT, get_settings
from docwise.generation.llm import LLMProvider, get_llm_or_fallback
from docwise.multimodal.visual import VisualCache, analyse_visual_pages
from docwise.multimodal.inventory import catalog
from docwise.pipeline.routing import plan,split_tasks,combine,localize
from docwise.pipeline.engine import Conversation, DocWiseEngine
from docwise.storage.workspace import Workspace

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"


class DocWiseService:
    def __init__(self, workspace: Workspace, llm: Optional[LLMProvider] = None):
        self.ws = workspace
        if llm is None:
            llm, self.llm_warning = get_llm_or_fallback()
        else:
            self.llm_warning = None
        self.llm = llm
        self.engine = DocWiseEngine(workspace, llm=llm)
        self.engine.llm_warning = self.llm_warning
        self.conversations: dict[str, Conversation] = {}
        self._cache = VisualCache(workspace.dir / "visual-cache")
        self._max_visual = int(os.environ.get("DOCWISE_MAX_VISUAL_PAGES", 12))

    # ------------------------------------------------------------------ documents
    def visual_analyser(self) -> Optional[Callable]:
        if not self.llm.is_live:
            return None
        return lambda doc, path: analyse_visual_pages(doc, path, self.llm, self._cache, max_pages=self._max_visual,
                                                      dpi=get_settings()["ingestion"]["render_dpi"])

    def upload(self, data: bytes, filename: str, progress=None) -> dict:
        rec, is_new = self.ws.register(data, filename)
        if is_new:
            self.ws.process(rec.doc_id, progress=progress, visual_analyser=self.visual_analyser())
        return {**rec.public(), "duplicate": not is_new}

    def documents(self) -> list[dict]:
        return [r.public() for r in self.ws.records.values()]

    def remove(self, doc_id: str) -> bool:
        rec = self.ws.records.get(doc_id)
        if not rec or not self.ws.remove(doc_id):
            return False
        self.conversations.clear()
        for page in range(1, rec.n_pages + 1):
            self._cache.remove(rec.sha256, page, self.llm.model)
        return True

    def status(self, doc_id: str) -> Optional[dict]:
        r = self.ws.records.get(doc_id)
        return r.public() if r else None

    def page_image(self, doc_id: str, page: int, dpi: int = 90) -> bytes:
        from docwise.ingestion.pdf_parser import render_page_png

        if doc_id not in self.ws.records:
            raise KeyError(doc_id)
        return render_page_png(self.ws.pdf_path(doc_id), page, dpi=dpi)

    # ------------------------------------------------------------------ chat
    def conversation(self, conv_id: str) -> Conversation:
        return self.conversations.setdefault(conv_id, Conversation())

    def reset_conversation(self, conv_id: str) -> None:
        self.conversations.pop(conv_id, None)

    def chat(self, message: str, doc_ids: Optional[list[str]] = None, conv_id: str = "default",
             action: Optional[str] = None) -> dict:
        """Single entry for the chat box: routes to QA / summary / compare / graph / tables."""
        ids = self.ws.indexed_doc_ids()
        if doc_ids is not None:ids &= set(doc_ids)
        plans=split_tasks(message,len(ids)) if not action else [plan(message,len(ids))]
        parts=[]
        for item in plans:
            task=action or item.task
            if action=="qa" and item.task in {"inventory","metadata","graph","summarize","caption_search"}:task=item.task
            out=self._execute(item.query,ids,conv_id,task)
            out["question"]=message
            out.setdefault("retrieval_debug",{}).update(language=item.language,normalized_query=item.query,route=task)
            localize(out,item.language,self.llm)
            parts.append(out)
        return parts[0] if len(parts)==1 else combine(parts,message)

    def _execute(self,message,ids,conv_id,task):
        conv=self.conversation(conv_id)
        if conv.selection is not None and conv.selection!=frozenset(ids):conv.turns.clear()
        conv.selection=frozenset(ids)
        if task == "summarize":
            kind, section = self.engine.summary_kind(message)
            out = self.engine.summarize(ids, kind=kind, section=section).to_dict()
        elif task in {"metadata","inventory","caption_search"}:
            out=catalog(self.ws,ids,task,message).to_dict()
        elif task == "compare":
            out = self.engine.compare(message, ids).to_dict()
        elif task == "graph":
            out = self.engine.analyse_graph(message, ids, conv).to_dict()
        elif task == "tables":
            targets = list(self.ws.indexed_doc_ids() if ids is None else ids & self.ws.indexed_doc_ids())
            tables = []
            for d in targets:
                for t in self.engine.extract_tables(d, query="", limit=sum(len(p.tables) for p in self.ws.docs[d].pages)):
                    tables.append({**t, "filename": self.ws.records[d].filename})
            out = {"question": message, "task": "tables", "status": "answered" if tables else "insufficient_evidence",
                   "answer": f"Found {len(tables)} relevant table(s)." if tables else "No tables were detected in the selected documents.",
                   "tables": tables, "citations": [], "evidence": [], "warnings": [], "timings_ms": {}}
        else:
            out = self.engine.ask(message, ids, conv).to_dict()
            task = out["task"]
        if (task in ("summarize", "compare") or (task=="tables" and not out.get("retrieval_debug"))) and out.get("status")=="answered":
            conv.add("user", message)
            conv.add("assistant", out.get("answer", "")[:1000])
        out["task"] = task
        out["llm"] = {"provider": self.llm.name, "model": self.llm.model, "live": self.llm.is_live}
        return out

    def ask(self, question, doc_ids=None, conv_id="default"):
        return self.chat(question, doc_ids, conv_id, action="qa")

    def summarize(self, doc_ids=None, kind="short", section=""):
        return self.engine.summarize(set(doc_ids) if doc_ids is not None else None, kind, section).to_dict()

    def compare(self, aspect, doc_ids=None):
        return self.engine.compare(aspect, set(doc_ids) if doc_ids is not None else None).to_dict()

    def analyse_graph(self, question, doc_ids=None, conv_id="default"):
        return self.chat(question, doc_ids, conv_id, action="graph")

    def tables(self, doc_id, page=None, query=""):
        return self.engine.extract_tables(doc_id, page, query)

    def evidence(self, query, doc_ids=None, k=6):
        res, dbg = self.engine.retrieve(query, set(doc_ids) if doc_ids is not None else None, final_k=k)
        return {"query": query, "results": [{**r.debug(), "text": r.chunk.text} for r in res], "debug": dbg}

    def stats(self) -> dict:
        return self.ws.stats()


def load_experiment_results(results_dir: Path = RESULTS_DIR) -> dict:
    """Read saved experiment artefacts. Only files that exist are returned – nothing is synthesised."""
    out = {"meta": {}, "summaries": {}}
    if not results_dir.exists():
        return out
    for p in sorted(results_dir.glob("*__meta.json")):
        out["meta"][p.name.replace("__meta.json", "")] = json.loads(p.read_text())
    for p in sorted(results_dir.glob("*__summary.csv")):
        import pandas as pd
        out["summaries"][p.name.replace("__summary.csv", "")] = pd.read_csv(p).to_dict(orient="records")
    for extra in ("sufficiency_threshold.json", "final_configuration.json", "experiment_status.json", "gate_replay.json", "extra_bm25.json", "limited_live.json"):
        p = results_dir / extra
        if p.exists():
            out[extra.replace(".json", "")] = json.loads(p.read_text())
    return out
