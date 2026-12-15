"""DocWise engine: the single entry point shared by Streamlit, FastAPI and notebooks.

Operations
  ask()            grounded QA with hybrid retrieval, reranking, sufficiency gate, safe calculator,
                   selective page images for the multimodal LLM, citation verification
  summarize()      hierarchical (map -> reduce) summaries: short / detailed / executive / key_points / section
  compare()        per-document retrieval for the same aspect, structured comparison with per-doc citations
  analyse_graph()  retrieval restricted to visual pages + page images to the multimodal model
  extract_tables() structured tables straight from the parser (no LLM involved)
  route()          natural-language intent routing so every operation also works from the chat box
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from docwise.citations.verify import bind_formula, build_citations, strip_invalid_citations, verify_citations
from docwise.config import get_settings
from docwise.generation.llm import LLMError, LLMProvider, get_llm_or_fallback
from docwise.generation.prompts import (CALC_PLAN, INSUFFICIENT, REWRITE, SYSTEM_QA, SYSTEM_SUMMARY,
                                        format_sources, qa_prompt)
from docwise.ingestion.pdf_parser import render_page_png
from docwise.reasoning.numeric import OPERATIONS, CalculationError, Operand, calculate
from docwise.reranking.cross_encoder import get_reranker
from docwise.retrieval.retriever import HybridRetriever
from docwise.storage.workspace import Workspace
from docwise.retrieval.statements import intent, lookup
from docwise.types import Answer, RetrievedChunk

log = logging.getLogger(__name__)

CALC_HINT = re.compile(r"\b(growth|grew|increase|decrease|decline|change|percent|percentage|%|cagr|ratio|margin|"
                       r"average|mean|total|sum|difference|how much (more|less)|compared|vs\.?|versus|max|min|highest|lowest)\b", re.I)
FOLLOWUP_HINT = re.compile(r"\b(it|its|they|them|that|this|those|these|previous|same|above|earlier|he|she)\b", re.I)


@dataclass
class Turn:
    role: str
    content: str


@dataclass
class Conversation:
    turns: list[Turn] = field(default_factory=list)
    max_turns: int = 8

    def add(self, role: str, content: str):
        self.turns.append(Turn(role, content))
        self.turns = self.turns[-self.max_turns * 2:]

    def render(self, n: int = 6) -> str:
        return "\n".join(f"{t.role.upper()}: {t.content[:600]}" for t in self.turns[-n:])


class DocWiseEngine:
    def __init__(self, workspace: Workspace, llm: Optional[LLMProvider] = None, use_reranker: Optional[bool] = None):
        self.ws = workspace
        s = get_settings()
        self.cfg = s["retrieval"]
        self.acfg = dict(s["answering"])
        if llm is None:
            llm, warn = get_llm_or_fallback()
            self.llm_warning = warn
        else:
            self.llm_warning = None
        self.llm = llm
        self.use_reranker = self.cfg["rerank"] if use_reranker is None else use_reranker

    # ------------------------------------------------------------------ retrieval
    def _retriever(self) -> HybridRetriever:
        return HybridRetriever(self.ws.corpus, reranker=get_reranker() if self.use_reranker else None,
                               rrf_k=self.cfg["rrf_k"])

    def retrieve(self, query: str, doc_ids: Optional[set[str]] = None, final_k: Optional[int] = None,
                 content_types: Optional[set[str]] = None) -> tuple[list[RetrievedChunk], dict]:
        doc_ids = set(doc_ids or self.ws.indexed_doc_ids()) & self.ws.indexed_doc_ids()
        if not doc_ids:
            return [], {"reason": "no indexed documents selected"}
        r = self._retriever()
        k = final_k or self.cfg["final_top_k"]
        res = r.retrieve(query, mode=self.cfg["mode"], k_dense=self.cfg["top_k_dense"], k_bm25=self.cfg["top_k_bm25"],
                         final_k=k * 3 if content_types else k, rerank=self.use_reranker,
                         rerank_top_n=self.cfg["rerank_top_n"], doc_ids=doc_ids)
        if content_types:
            res = [x for x in res if x.chunk.content_type in content_types or self._is_visual_page(x)][:k]
        dbg = {"mode": self.cfg["mode"], "embedding": self.ws.embedding_key, "rerank": self.use_reranker,
               "timings_ms": r.last_timings, "candidates": [x.debug() for x in res]}
        return res, dbg

    def _is_visual_page(self, rc: RetrievedChunk) -> bool:
        doc = self.ws.docs.get(rc.chunk.doc_id)
        if not doc:
            return False
        return any(doc.pages[p - 1].is_visual for p in range(rc.chunk.page_start, rc.chunk.page_end + 1)
                   if 0 < p <= len(doc.pages))

    def sufficient(self, evidence: list[RetrievedChunk]) -> tuple[bool, Optional[float]]:
        """Evidence-sufficiency gate. Uses the max reranker logit (calibrated on QASPER dev).
        This is a retrieval-relevance threshold, NOT a probability that the answer is correct."""
        if not evidence:
            return False, None
        scores = [e.rerank_score for e in evidence if e.rerank_score is not None]
        if not scores:
            return True, None  # no reranker -> cannot gate; LLM instruction still enforces refusal
        top = max(scores)
        return top >= self.acfg["sufficiency_threshold"], top

    # ------------------------------------------------------------------ helpers
    def _rewrite(self, question: str, conv: Optional[Conversation]) -> str:
        if not conv or not conv.turns:
            return question
        if not FOLLOWUP_HINT.search(question) and not re.match(r"^(?:and |what about |how about )", question, re.I):
            return question
        if self.llm.is_live:
            try:
                r = self.llm.generate(REWRITE.format(history=conv.render(), question=question), max_output_tokens=120)
                q = r.text.strip().split("\n")[0]
                if 3 < len(q) < 400:
                    return q
            except LLMError:
                pass
        # heuristic fallback: prepend the previous user question for context
        prev = next((t.content for t in reversed(conv.turns) if t.role == "user"), "")
        return f"{prev} {question}".strip()

    def _calculation(self, question: str, evidence: list[RetrievedChunk]) -> tuple[Optional[dict], list[str]]:
        if not CALC_HINT.search(question) or not self.llm.is_live:
            return None, []
        try:
            r = self.llm.generate(CALC_PLAN.format(ops=", ".join(sorted(OPERATIONS)), question=question,
                                                   sources=format_sources(evidence)), json_mode=True, max_output_tokens=600)
            plan = r.json()
        except (LLMError, ValueError) as e:
            return None, [f"calculation planning failed: {e}"]
        if not plan.get("needs_calculation"):
            return None, []
        try:
            ops = [Operand(label=str(o.get("label", "")), value=float(o["value"]), unit=str(o.get("unit") or ""),
                           source_id=str(o.get("source_id") or "")) for o in plan.get("operands", [])]
            ev = {f"S{i}": rc.chunk.text for i, rc in enumerate(evidence, 1)}
            res = calculate(plan.get("operation", ""), ops, evidence=ev, years=plan.get("years"))
        except (CalculationError, KeyError, TypeError, ValueError) as e:
            return None, [f"calculation rejected: {e}"]
        warn = list(res.warnings)
        if not res.verified_operands:
            warn.append("calculation not used: at least one operand could not be verified in the evidence")
            return {**res.to_dict(), "used": False}, warn
        return {**res.to_dict(), "used": True}, warn

    def _page_images(self, evidence: list[RetrievedChunk]) -> tuple[list[bytes], list[str]]:
        imgs, refs = [], []
        maxn = self.acfg["max_visual_pages_per_answer"]
        dpi = get_settings()["ingestion"]["render_dpi"]
        for rc in evidence:
            if len(imgs) >= maxn:
                break
            if rc.chunk.content_type == "visual" or self._is_visual_page(rc):
                ref = f"{rc.chunk.doc_id}:{rc.chunk.page_start}"
                if ref in refs:
                    continue
                try:
                    imgs.append(render_page_png(self.ws.pdf_path(rc.chunk.doc_id), rc.chunk.page_start, dpi=dpi))
                    refs.append(ref)
                except Exception as e:  # noqa: BLE001
                    log.info("page render failed: %s", e)
        return imgs, refs

    def _finish(self, ans: Answer, text: str, evidence: list[RetrievedChunk]) -> Answer:
        text = bind_formula(text, ans.calculation, evidence)
        rep = verify_citations(text, evidence, ans.calculation)
        text = strip_invalid_citations(text, rep)
        ans.answer = text
        ans.citations = build_citations(evidence, rep.valid_ids)
        ans.retrieval_debug["citation_check"] = rep.to_dict()
        if rep.invalid_ids:
            ans.warnings.append(f"removed {len(rep.invalid_ids)} citation(s) that did not match retrieved sources")
        if INSUFFICIENT in text:
            ans.retrieval_debug["decision"] = "insufficient_document_evidence"
            ans.status = "insufficient_evidence"
            ans.citations = []
        elif not rep.valid_ids or ((self.llm.is_live or ans.retrieval_debug.get("statement_row")) and ans.task == "qa" and (
                rep.invalid_ids or not rep.sentence_support or rep.uncited_numbers or
                any(row["missing_numbers"] for row in rep.sentence_support))):
            ans.retrieval_debug["decision"] = "citation_verification_failure"
            ans.answer, ans.status, ans.citations = INSUFFICIENT, "insufficient_evidence", []
            ans.warnings.append("Answer withheld because its citations or figures could not be verified.")
        elif rep.uncited_sentences or rep.mean_support < 0.3:
            ans.warnings.append("Some claims lack direct lexical support. Check the cited pages.")
        ans.retrieval_debug.setdefault("decision", ans.status)
        # attach tables for cited table chunks
        for c in ans.citations:
            if c.content_type == "table":
                doc = self.ws.docs.get(c.doc_id)
                ch = next((x for x in self.ws.chunks.get(c.doc_id, []) if x.chunk_id == c.chunk_id), None)
                if doc and ch and ch.table_id:
                    for t in doc.pages[ch.page_start - 1].tables:
                        if t.table_id == ch.table_id:
                            c.table_markdown = t.to_markdown(max_rows=30)
        return ans

    # ------------------------------------------------------------------ QA
    def ask(self, question: str, doc_ids: Optional[set[str]] = None, conversation: Optional[Conversation] = None,
            task: str = "qa", content_types: Optional[set[str]] = None) -> Answer:
        t0 = time.perf_counter()
        ans = Answer(question=question, answer="", status="answered", task=task)
        if self.llm_warning:
            ans.warnings.append(self.llm_warning)
        query = self._rewrite(question, conversation)
        if query != question:
            ans.retrieval_debug["rewritten_query"] = query
        spec = intent(query) if task == "qa" and not content_types else None
        try:
            evidence, dbg = self.retrieve(query, doc_ids, content_types=content_types)
            dbg["query"] = query
            dbg["initial_sufficient"] = self.sufficient(evidence)[0]
            direct = lookup(self.ws, doc_ids, spec) if spec else None
            if direct:
                row, answer, ans.calculation = direct
                ans.evidence = [row]
                ans.retrieval_debug.update(dbg, statement_row=row.chunk.text, generation="deterministic")
                self._finish(ans, answer, ans.evidence)
                ans.timings_ms["total"] = round((time.perf_counter()-t0)*1000, 1)
                if conversation is not None:
                    conversation.add("user", question)
                    conversation.add("assistant", ans.answer)
                return ans
            if not self.sufficient(evidence)[0] or spec:
                retry = re.sub(r"\b(?:revenues?|consolidated sales)\b", "total net sales", query, flags=re.I)
                if retry == query:
                    retry = re.sub(r"\b(what|was|were|the|how|is|are|please)\b|[?]", " ", query, flags=re.I)
                    retry = " ".join(retry.split()) or query
                more, details = self.retrieve(retry, doc_ids, content_types=content_types)
                dbg["retry"] = dict(details, query=retry)
                if self.sufficient(more)[0]:
                    evidence = (more + [e for e in evidence if e.chunk.chunk_id not in
                                        {m.chunk.chunk_id for m in more}])[:self.cfg["final_top_k"]]
        except (RuntimeError, OSError, ValueError) as exc:
            ans.status, ans.answer = "error", "Document retrieval failed. Please retry."
            ans.retrieval_debug.update(decision="retrieval_failure", error_type=type(exc).__name__)
            return ans
        ans.retrieval_debug.update(dbg)
        t_ret = time.perf_counter()
        ok, top = self.sufficient(evidence)
        ans.retrieval_debug["top_rerank_score"] = top
        ans.evidence = evidence
        if spec and not all(any(re.search(rf"\b{y}\b", e.chunk.text) for e in evidence) for y in spec[1]):
            ok = False
        if not ok:
            ans.retrieval_debug["decision"] = "insufficient_document_evidence" if evidence else "retrieval_failure"
            ans.status, ans.answer = "insufficient_evidence", INSUFFICIENT
            ans.timings_ms = {"retrieval": (t_ret - t0) * 1000, "total": (time.perf_counter() - t0) * 1000}
            return ans
        calc, cw = self._calculation(query, evidence)
        ans.warnings += cw
        ans.calculation = calc
        imgs, refs = self._page_images(evidence) if self.llm.is_live else ([], [])
        ans.retrieval_debug["page_images_sent"] = refs
        try:
            r = self.llm.generate(qa_prompt(question, evidence, calc if calc and calc.get("used") else None,
                                            conversation.render() if conversation and query != question else "", len(imgs)),
                                  system=SYSTEM_QA, images=imgs)
        except LLMError:
            ans.retrieval_debug["decision"] = "api_failure"
            ans.status, ans.answer = "error", "The language model request failed."
            return ans
        ans.usage = {"model": r.model, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                     "images": r.images_sent, "est_cost_usd": self.llm.estimate_cost(r)}
        ans.retrieval_debug["generation"] = r.model
        self._finish(ans, r.text, evidence)
        ans.timings_ms = {"retrieval": round((t_ret - t0) * 1000, 1), **{k: round(v, 1) for k, v in dbg.get("timings_ms", {}).items()},
                          "llm": round(r.latency_ms, 1), "total": round((time.perf_counter() - t0) * 1000, 1)}
        if conversation is not None:
            conversation.add("user", question)
            conversation.add("assistant", ans.answer)
        return ans

    # ------------------------------------------------------------------ summarisation
    def summarize(self, doc_ids: Optional[set[str]] = None, kind: str = "short", section: str = "") -> Answer:
        t0 = time.perf_counter()
        doc_ids = set(doc_ids or self.ws.indexed_doc_ids()) & self.ws.indexed_doc_ids()
        ans = Answer(question=f"{kind} summary" + (f" of {section}" if section else ""), answer="", status="answered", task="summarize")
        if self.llm_warning:
            ans.warnings.append(self.llm_warning)
        if not doc_ids:
            ans.status, ans.answer = "insufficient_evidence", "No indexed documents are selected."
            return ans
        if section:
            # section-specific: retrieve the section, summarise only that evidence
            ev, dbg = self.retrieve(section, doc_ids, final_k=8)
            ans.retrieval_debug = dbg
            groups = {"section": ev}
        else:
            groups = {}
            for d in doc_ids:
                groups[d] = [RetrievedChunk(chunk=c, score=0, rank=i) for i, c in enumerate(self.ws.chunks[d], 1)
                             if c.content_type == "text"]
        budget = self.acfg["summary_section_tokens"]
        style = {"short": "a 4-6 sentence summary", "detailed": "a detailed structured summary with headings",
                 "executive": "an executive summary: purpose, key findings, numbers, risks, recommendations",
                 "key_points": "a bullet list of the 8-12 most important points",
                 "chapter": "a chapter-by-chapter summary using the section headings"}.get(kind, "a concise summary")
        partials, used = [], []
        for g, chunks in groups.items():
            # map step: pack consecutive chunks into sections that fit the budget
            sections, cur, tok = [], [], 0
            for rc in chunks:
                if tok + rc.chunk.n_tokens > budget and cur:
                    sections.append(cur); cur, tok = [], 0
                cur.append(rc); tok += rc.chunk.n_tokens
            if cur:
                sections.append(cur)
            if len(sections) > 24:  # very long docs: sample evenly to bound API cost
                step = len(sections) / 24
                sections = [sections[int(i * step)] for i in range(24)]
            for sec in sections:
                text = "\n".join(f"[p.{rc.chunk.page_start}] {rc.chunk.text}" for rc in sec)
                try:
                    r = self.llm.generate(f"Summarise this part of '{sec[0].chunk.filename}' in 3-6 bullet points with page refs."
                                          f"\n<source>\n{text}\n</source>", system=SYSTEM_SUMMARY, max_output_tokens=500)
                    partials.append(f"### {sec[0].chunk.filename} (pp.{sec[0].chunk.page_start}-{sec[-1].chunk.page_end})\n{r.text}")
                    used += sec[:1]
                except LLMError as e:
                    ans.warnings.append(f"partial summary failed: {e}")
        if not partials:
            ans.status, ans.answer = "error", "Summarisation failed."
            return ans
        if len(partials) == 1 and kind == "short" and not self.llm.is_live:
            final = partials[0]
        else:
            try:
                r = self.llm.generate(f"Combine these partial summaries into {style}. Keep page refs [p.N]. "
                                      f"Do not add facts.\n<source>\n" + "\n\n".join(partials) + "\n</source>",
                                      system=SYSTEM_SUMMARY, max_output_tokens=1500)
                final = r.text
            except LLMError as e:
                final = "\n\n".join(partials)
                ans.warnings.append(f"reduce step failed: {e}")
        ans.answer = final
        ans.evidence = used
        ans.citations = build_citations(used, [f"S{i}" for i in range(1, len(used) + 1)], excerpt_chars=300)
        ans.timings_ms = {"total": round((time.perf_counter() - t0) * 1000, 1)}
        ans.retrieval_debug["n_sections_summarised"] = len(partials)
        return ans

    # ------------------------------------------------------------------ comparison
    def compare(self, aspect: str, doc_ids: Optional[set[str]] = None, per_doc_k: int = 4) -> Answer:
        t0 = time.perf_counter()
        doc_ids = sorted(set(doc_ids or self.ws.indexed_doc_ids()) & self.ws.indexed_doc_ids())
        ans = Answer(question=aspect, answer="", status="answered", task="compare")
        if self.llm_warning:
            ans.warnings.append(self.llm_warning)
        if len(doc_ids) < 2:
            ans.status, ans.answer = "insufficient_evidence", "Select at least two indexed documents to compare."
            return ans
        evidence: list[RetrievedChunk] = []
        per_doc = {}
        for d in doc_ids:
            ev, _ = self.retrieve(aspect, {d}, final_k=per_doc_k)
            ok, top = self.sufficient(ev)
            per_doc[self.ws.records[d].filename] = {"sufficient": ok, "top_score": top}
            evidence += ev
        ans.retrieval_debug = {"per_document": per_doc}
        ans.evidence = evidence
        if not any(v["sufficient"] for v in per_doc.values()):
            ans.status, ans.answer = "insufficient_evidence", INSUFFICIENT
            return ans
        missing = [k for k, v in per_doc.items() if not v["sufficient"]]
        note = f"\nNote: weak or no evidence was found in: {', '.join(missing)}. Say so explicitly for those documents." if missing else ""
        prompt = (f"QUESTION: Compare the selected documents on: {aspect}\n"
                  f"Produce a Markdown comparison table (one column per document) followed by 3-5 bullet differences. "
                  f"Every cell/claim must cite the source of THAT document.{note}\n\nSOURCES:\n{format_sources(evidence)}")
        try:
            r = self.llm.generate(prompt, system=SYSTEM_QA)
        except LLMError as e:
            ans.status, ans.answer = "error", str(e)
            return ans
        ans.usage = {"model": r.model, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens}
        self._finish(ans, r.text, evidence)
        ans.timings_ms = {"total": round((time.perf_counter() - t0) * 1000, 1)}
        return ans

    # ------------------------------------------------------------------ graphs & tables
    def analyse_graph(self, question: str, doc_ids: Optional[set[str]] = None,
                      conversation: Optional[Conversation] = None) -> Answer:
        ans = self.ask(question, doc_ids, conversation, task="graph", content_types={"visual"})
        if not ans.retrieval_debug.get("page_images_sent") and ans.status == "answered":
            ans.warnings.append("no chart page image could be attached; answer is based on extracted text/visual descriptions")
        return ans

    def extract_tables(self, doc_id: str, page: Optional[int] = None, query: str = "", limit: int = 10) -> list[dict]:
        doc = self.ws.docs.get(doc_id)
        if not doc:
            return []
        tables = [t for p in doc.pages for t in p.tables if page is None or t.page == page]
        if query:
            ev, _ = self.retrieve(query, {doc_id}, final_k=limit, content_types={"table"})
            ids = [e.chunk.table_id for e in ev if e.chunk.table_id]
            order = {tid: i for i, tid in enumerate(dict.fromkeys(ids))}
            tables = sorted([t for t in tables if t.table_id in order], key=lambda t: order[t.table_id])
        return [{"table_id": t.table_id, "page": t.page, "caption": t.caption, "units": t.units,
                 "header": t.header, "rows": t.rows, "markdown": t.to_markdown(max_rows=50)} for t in tables[:limit]]

    # ------------------------------------------------------------------ routing
    def route(self, message: str) -> str:
        m = message.lower()
        if re.search(r"\b(summar(y|ise|ize)|key (points|findings)|overview|tl;?dr)\b", m):
            return "summarize"
        if re.search(r"\b(compare|comparison|difference between|differences|versus|vs\.?)\b", m) and len(self.ws.indexed_doc_ids()) > 1:
            return "compare"
        if re.search(r"\b(chart|graph|plot|figure|diagram|visual|trend line|bar|pie)\b", m):
            return "graph"
        if re.search(r"\b(extract|show|list)\b.*\btables?\b", m):
            return "tables"
        return "qa"

    def summary_kind(self, message: str) -> tuple[str, str]:
        m = message.lower()
        kind = ("executive" if "executive" in m else "detailed" if "detail" in m else
                "key_points" if re.search(r"key (points|findings)|important points|bullet", m) else
                "chapter" if "chapter" in m else "short")
        sec = re.search(r"(?:section|chapter|part)\s+(?:on|about|of)?\s*[\"']?([^\"'?]+)", message, re.I)
        return kind, (sec.group(1).strip() if sec and kind != "chapter" else "")
