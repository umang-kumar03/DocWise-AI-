"""DocWise AI – Streamlit single-page workspace (design Option A: premium ChatGPT-style).

Run locally:   streamlit run app.py
Modes:
  * local-service (default): Streamlit calls the shared core in-process – works on Streamlit Community Cloud.
  * fastapi:     set DOCWISE_API_URL=http://localhost:8000 to call the FastAPI backend instead.
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
try:  # Streamlit Cloud secrets -> environment (never printed)
    import os

    for k in ("GEMINI_API_KEY", "DOCWISE_LLM_MODEL", "DOCWISE_API_URL"):
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
except Exception:  # noqa: BLE001 - no secrets file
    pass

from docwise.ingestion.validator import PDFValidationError  # noqa: E402
from frontend.client import make_client  # noqa: E402
from frontend.components import evaluation  # noqa: E402
from frontend.components.answer import render_answer  # noqa: E402

st.set_page_config(page_title="DocWise AI", page_icon="◆", layout="centered", initial_sidebar_state="expanded")
st.markdown(f"<style>{(ROOT / 'frontend' / 'styles' / 'theme.css').read_text()}</style>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- session state
ss = st.session_state
if "session_id" not in ss:
    ss.session_id = uuid.uuid4().hex           # isolates this browser session's documents
    ss.conv_id = uuid.uuid4().hex[:12]
    ss.messages = []
    ss.processed_uploads = set()
    ss.selected = {}
    ss.show_eval = False
    ss.pending = None
if "client" not in ss:
    ss.client = make_client(ss.session_id)
client = ss.client
if os.getenv("DOCWISE_RETRIEVAL_MODE") == "bm25":
    st.caption("Keyword retrieval (BM25) · Semantic search disabled")

ACTIONS = {
    "Ask PDF": None,
    "Summarize": ("summarize", "Give me a short summary of the selected documents."),
    "Compare PDFs": ("compare", "Compare the selected documents: key topics, main figures and conclusions."),
    "Analyse Graph": ("graph", "Describe the main charts or graphs: what they show, axes, units and trends."),
    "Extract Table": ("tables", "Extract the main tables from the selected documents."),
}

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div class='dw-brand'><span>◆</span>DocWise AI</div>", unsafe_allow_html=True)
    uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed",
                               help="PDFs from any domain. Max size is configurable (default 50 MB).")
    for up in uploads or []:
        key = f"{up.name}:{up.size}:{getattr(up, 'file_id', '')}"
        if key in ss.processed_uploads:
            continue
        ss.processed_uploads.add(key)
        with st.status(f"Processing {up.name}", expanded=False) as status:
            bar = st.progress(0.0)
            try:
                rec = client.upload(up.getvalue(), up.name, progress=lambda stage, f: bar.progress(min(f, 1.0), text=stage))
                ss.selected[rec["doc_id"]] = True
                msg = "already uploaded (duplicate)" if rec.get("duplicate") else \
                    f"indexed · {rec['n_pages']} pages · {rec['n_chunks']} chunks"
                status.update(label=f"{up.name}: {msg}", state="complete")
            except PDFValidationError as e:
                status.update(label=f"{up.name}: {e}", state="error")
            except Exception:  # noqa: BLE001
                status.update(label=f"{up.name}: processing failed. Check the PDF and model availability.", state="error")

    docs = client.documents()
    st.markdown("<div style='font-size:.7rem;color:#8592a6;text-transform:uppercase;margin-top:.6rem'>Documents</div>",
                unsafe_allow_html=True)
    if not docs:
        st.caption("No documents yet.")
    for d in docs:
        c1, c2 = st.columns([0.86, 0.14])
        cls = {"indexed": "dw-ok", "failed": "dw-bad"}.get(d["status"], "dw-busy")
        with c1:
            ss.selected[d["doc_id"]] = st.checkbox(
                d["filename"], value=ss.selected.get(d["doc_id"], True), key=f"sel_{d['doc_id']}",
                disabled=d["status"] != "indexed")
            st.markdown(f"<div class='dw-sub'>{d['n_pages']} pages · {d['size_bytes']/1e6:.1f} MB · "
                        f"<span class='{cls}'>{d['status']}</span>"
                        f"{' · ' + str(d['n_tables']) + ' tables' if d['n_tables'] else ''}</div>", unsafe_allow_html=True)
        with c2:
            if st.button("✕", key=f"rm_{d['doc_id']}", help="Remove document"):
                client.remove(d["doc_id"])
                ss.messages = []
                ss.conv_id = uuid.uuid4().hex[:12]
                ss.selected.pop(d["doc_id"], None)
                st.rerun()
    if docs:
        s = client.stats()
        st.markdown(f"<div class='dw-stats'>{s['documents']} docs · {s['pages']} pages · {s['chunks']} chunks · "
                    f"{s['tables']} tables · {s['visual_pages']} visual pages</div>", unsafe_allow_html=True)
    if st.button("⟲  New conversation", width="stretch"):
        client.reset_conversation(ss.conv_id)
        ss.conv_id = uuid.uuid4().hex[:12]
        ss.messages = []
        st.rerun()
    with st.expander("Model Performance & Evaluation"):
        evaluation.compact(client.experiments())
        if st.button("Open full evaluation", key="open_eval"):
            ss.show_eval = not ss.show_eval
            st.rerun()
    with st.expander("About Project"):
        info = client.llm_info
        engine = getattr(getattr(client, "svc", None), "engine", None)
        revision = getattr(engine, "grounding_revision", "unknown")
        st.caption("Hybrid RAG: PyMuPDF parsing → structure-aware chunking → MiniLM/BGE embeddings + FAISS, BM25 → "
                   "Reciprocal Rank Fusion → cross-encoder reranking → safe Python calculator → Gemini Flash answer "
                   "with verified citations. Pretrained models only; new PDFs need no retraining.")
        st.caption(f"LLM: {info['provider']} · {info['model']} · {'live' if info['live'] else 'offline mode'} · "
                   f"mode: {client.mode} · Grounding revision {revision}")
        st.caption("Privacy: text and selected page images of your documents are sent to the configured LLM provider.")
        ss.show_tech = st.toggle("Show technical evidence view", value=ss.get("show_tech", False))

# ----------------------------------------------------------------------------- main
info = client.llm_info
selected_ids = [d["doc_id"] for d in docs if d["status"] == "indexed" and ss.selected.get(d["doc_id"], True)]

if ss.show_eval:
    with st.container(border=True):
        evaluation.full(client.experiments())
        if st.button("Close evaluation"):
            ss.show_eval = False
            st.rerun()

if not docs:
    st.markdown("<div class='dw-empty'><h1>Ask anything about your documents</h1><p>Upload one or more PDFs – reports, "
                "papers, notes, policies, manuals – using the sidebar. DocWise AI answers with page-level citations, "
                "reads tables and charts, and calculates with verified numbers.</p></div>", unsafe_allow_html=True)
    st.caption("Supported: text PDFs (scanned pages via OCR where available). Document content may be sent to the "
               "configured LLM provider.")
elif not ss.messages:
    st.markdown(f"#### {len(selected_ids)} document(s) selected")
    st.caption("Ask a question, or use a quick action below. Everything happens in this conversation.")

if not info["live"] and docs:
    st.info("Limited demo · Gemini is offline. Answers use an offline extractive fallback (quotes the best evidence). "
            "Add GEMINI_API_KEY for generated answers, chart reading and summaries.", icon="ℹ️")

for i, m in enumerate(ss.messages):
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "📘"):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_answer(m["data"], client, i, show_tech=ss.get("show_tech", False))

# quick actions
if docs:
    cols = st.columns(len(ACTIONS))
    for (label, spec), col in zip(ACTIONS.items(), cols):
        if col.button(label, key=f"act_{label}", width="stretch"):
            if spec is None:
                st.toast("Type your question in the box below.")
            else:
                ss.pending = spec

prompt = st.chat_input("Ask a question about the selected documents…", disabled=not docs)
action = None
if ss.pending:
    action, prompt = ss.pending
    ss.pending = None

if prompt:
    if not selected_ids:
        st.warning("Select at least one indexed document in the sidebar.")
    else:
        ss.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="📘"):
            with st.spinner("Retrieving evidence and composing the answer…"):
                try:
                    data = client.chat(prompt, selected_ids, ss.conv_id, action)
                except Exception:  # noqa: BLE001
                    data = {"answer": "Request failed. Please check your document selection and try again.", "status": "error", "citations": [], "warnings": []}
            render_answer(data, client, len(ss.messages), show_tech=ss.get("show_tech", False))
        ss.messages.append({"role": "assistant", "data": data})
