"""Pydantic request/response schemas for the DocWise API."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    doc_ids: Optional[list[str]] = None
    conversation_id: str = Field("default", pattern=r"^[A-Za-z0-9_-]{1,64}$")

    @field_validator("question")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


class ChatRequest(AskRequest):
    action: Optional[Literal["qa", "summarize", "compare", "graph", "tables"]] = None


class SummarizeRequest(BaseModel):
    doc_ids: Optional[list[str]] = None
    kind: Literal["short", "detailed", "executive", "key_points", "chapter"] = "short"
    section: str = Field("", max_length=300)


class CompareRequest(BaseModel):
    aspect: str = Field(..., min_length=2, max_length=1000)
    doc_ids: list[str] = Field(..., min_length=2)


class EvidenceRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    doc_ids: Optional[list[str]] = None
    k: int = Field(6, ge=1, le=30)


class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    n_pages: int
    size_bytes: int
    status: str
    progress: float
    message: str = ""
    n_chunks: int = 0
    n_tables: int = 0
    n_visual_pages: int = 0
    warnings: list = []
    duplicate: bool = False
    timings: dict = {}


class AnswerOut(BaseModel):
    question: str
    answer: str
    status: str
    task: str = "qa"
    citations: list[dict[str, Any]] = []
    calculation: Optional[dict[str, Any]] = None
    evidence: list[dict[str, Any]] = []
    retrieval_debug: dict[str, Any] = {}
    timings_ms: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    warnings: list[str] = []
    tables: Optional[list[dict[str, Any]]] = None
    llm: Optional[dict[str, Any]] = None


class ErrorOut(BaseModel):
    error: str
    code: str
    request_id: str
