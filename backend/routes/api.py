"""API routes. Every route is scoped to a workspace (X-Workspace-Id header) for session isolation."""
from __future__ import annotations

import asyncio
import re
import threading


from fastapi import APIRouter, BackgroundTasks, Depends, File, Header, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from backend.schemas.models import (AnswerOut, AskRequest, ChatRequest, CompareRequest, DocumentOut,
                                    EvidenceRequest, SummarizeRequest)
from docwise.config import get_settings
from docwise.ingestion.validator import PDFValidationError
from docwise.pipeline.service import DocWiseService, load_experiment_results
from docwise.storage.workspace import REGISTRY

router = APIRouter()
_WS = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
_services: dict[str, DocWiseService] = {}
_lock = threading.Lock()


def service(x_workspace_id: str = Header(..., description="Opaque workspace/session id (6-64 chars [A-Za-z0-9_-])")) -> DocWiseService:
    if not _WS.match(x_workspace_id):
        raise HTTPException(400, "invalid X-Workspace-Id")
    with _lock:
        if x_workspace_id not in _services:
            _services[x_workspace_id] = DocWiseService(REGISTRY.get(x_workspace_id))
        return _services[x_workspace_id]


async def _timed(fn, *a, **kw):
    timeout = get_settings()["app"]["request_timeout_s"]
    try:
        return await asyncio.wait_for(run_in_threadpool(fn, *a, **kw), timeout=timeout)
    except asyncio.TimeoutError as e:
        raise HTTPException(504, f"operation exceeded {timeout}s timeout") from e


@router.get("/health")
def health():
    s = get_settings()
    return {"status": "ok", "llm_provider": s["llm"]["provider"], "llm_model": s["llm"]["model_id"],
            "gemini_key_configured": bool(s.gemini_api_key), "embedding_model": s["retrieval"]["embedding_model"]}


@router.post("/documents", response_model=list[DocumentOut], status_code=202)
async def upload(background: BackgroundTasks, files: list[UploadFile] = File(...), svc: DocWiseService = Depends(service)):
    """Validate + store uploads immediately; parsing/indexing runs in the background (poll /documents/{id})."""
    s = get_settings()
    out = []
    for f in files:
        data = await f.read(int(s["app"]["max_upload_mb"] * 1024 * 1024) + 1)
        try:
            rec, is_new = svc.ws.register(data, f.filename or "upload.pdf")
        except PDFValidationError as e:
            raise HTTPException(400, detail={"code": e.code, "message": str(e)}) from e
        if is_new:
            background.add_task(svc.ws.process, rec.doc_id, None, svc.visual_analyser())
        out.append(DocumentOut(**rec.public(), duplicate=not is_new))
    return out


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(svc: DocWiseService = Depends(service)):
    return [DocumentOut(**d) for d in svc.documents()]


@router.get("/documents/{doc_id}", response_model=DocumentOut)
def document_status(doc_id: str, svc: DocWiseService = Depends(service)):
    st = svc.status(doc_id)
    if not st:
        raise HTTPException(404, "document not found")
    return DocumentOut(**st)


@router.post("/documents/{doc_id}/process", response_model=DocumentOut)
async def reprocess(doc_id: str, svc: DocWiseService = Depends(service)):
    if doc_id not in svc.ws.records:
        raise HTTPException(404, "document not found")
    rec = await _timed(svc.ws.process, doc_id, None, svc.visual_analyser())
    return DocumentOut(**rec.public())


@router.delete("/documents/{doc_id}")
def remove_document(doc_id: str, svc: DocWiseService = Depends(service)):
    if not svc.remove(doc_id):
        raise HTTPException(404, "document not found")
    return {"removed": doc_id}


@router.get("/documents/{doc_id}/pages/{page}/image")
def page_image(doc_id: str, page: int, dpi: int = Query(90, ge=50, le=200), svc: DocWiseService = Depends(service)):
    try:
        return Response(svc.page_image(doc_id, page, dpi), media_type="image/png")
    except KeyError as e:
        raise HTTPException(404, "document not found") from e
    except (ValueError, IndexError) as e:
        raise HTTPException(400, "invalid page") from e


@router.get("/documents/{doc_id}/tables")
def tables(doc_id: str, page: int | None = None, query: str = "", svc: DocWiseService = Depends(service)):
    if doc_id not in svc.ws.records:
        raise HTTPException(404, "document not found")
    return svc.tables(doc_id, page, query)


@router.post("/chat", response_model=AnswerOut)
async def chat(req: ChatRequest, svc: DocWiseService = Depends(service)):
    return AnswerOut(**await _timed(svc.chat, req.question, req.doc_ids, req.conversation_id, req.action))


@router.post("/ask", response_model=AnswerOut)
async def ask(req: AskRequest, svc: DocWiseService = Depends(service)):
    return AnswerOut(**await _timed(svc.ask, req.question, req.doc_ids, req.conversation_id))


@router.post("/summarize", response_model=AnswerOut)
async def summarize(req: SummarizeRequest, svc: DocWiseService = Depends(service)):
    return AnswerOut(**await _timed(svc.summarize, req.doc_ids, req.kind, req.section))


@router.post("/compare", response_model=AnswerOut)
async def compare(req: CompareRequest, svc: DocWiseService = Depends(service)):
    return AnswerOut(**await _timed(svc.compare, req.aspect, req.doc_ids))


@router.post("/graph", response_model=AnswerOut)
async def graph(req: AskRequest, svc: DocWiseService = Depends(service)):
    return AnswerOut(**await _timed(svc.analyse_graph, req.question, req.doc_ids, req.conversation_id))


@router.post("/evidence")
async def evidence(req: EvidenceRequest, svc: DocWiseService = Depends(service)):
    return await _timed(svc.evidence, req.query, req.doc_ids, req.k)


@router.delete("/conversations/{conv_id}")
def reset_conversation(conv_id: str, svc: DocWiseService = Depends(service)):
    svc.reset_conversation(conv_id)
    return {"reset": conv_id}


@router.get("/experiments")
def experiments():
    return load_experiment_results()


