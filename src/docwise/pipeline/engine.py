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

from docwise.citations.verify import (
    bind_formula,
    build_citations,
    strip_invalid_citations,
    supported_subset,
    verify_citations,
)
from docwise.citations.summary import supported_summary
from docwise.config import get_settings
from docwise.generation.llm import LLMError, LLMProvider, MockLLM, get_llm_or_fallback
from docwise.generation.prompts import CALC_PLAN, INSUFFICIENT, REWRITE, SYSTEM_QA, SYSTEM_SUMMARY, format_sources, qa_prompt
from docwise.ingestion.pdf_parser import render_page_png
from docwise.reasoning.numeric import OPERATIONS, CalculationError, Operand, calculate, calculate_steps
from docwise.reranking.cross_encoder import get_reranker
from docwise.retrieval.context import comparison_excerpts, enrich, merge, quoted_span, reformulate
from docwise.retrieval.retriever import HybridRetriever
from docwise.retrieval.structure import extract, validate_markdown
from docwise.multimodal.inventory import visual_candidates
from docwise.pipeline.routing import plan
from docwise.retrieval.statements import intent, lookup
from docwise.storage.workspace import Workspace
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
    selection: frozenset[str] | None = None

    def add(self, role: str, content: str):
        self.turns.append(Turn(role, content))
        self.turns = self.turns[-self.max_turns * 2:]

    def render(self, n: int = 6) -> str:
        return "\n".join(f"{t.role.upper()}: {t.content[:600]}" for t in self.turns[-n:])


class DocWiseEngine:
    grounding_revision = 7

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
        doc_ids = set(self.ws.indexed_doc_ids() if doc_ids is None else doc_ids) & self.ws.indexed_doc_ids()
        if not doc_ids:
            return [], {"reason": "no indexed documents selected"}
        quoted = quoted_span(query, self.ws.docs, doc_ids) if not content_types else []
        if len(quoted) == 1:
            return quoted, {"mode":"exact_quote", "candidates":[quoted[0].debug()]}
        r = self._retriever()
        k = final_k or self.cfg["final_top_k"]
        res = r.retrieve(query, mode=self.cfg["mode"], k_dense=self.cfg["top_k_dense"], k_bm25=self.cfg["top_k_bm25"],
                         final_k=k * 3 if content_types else k, rerank=self.use_reranker,
                         rerank_top_n=self.cfg["rerank_top_n"], doc_ids=doc_ids)
        if content_types:
            res = [x for x in res if x.chunk.content_type in content_types or
                   ("visual" in content_types and self._is_visual_page(x))][:k]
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
        previous = next((t.content for t in reversed(conv.turns) if t.role == "user"), "")
        replacement = re.fullmatch(r"(?:and )?(?:what about |how about |what was it |what was that )?(?:in |for )?(\d{4})[?. ]*",question,re.I)
        if replacement and len(re.findall(r"\b(?:19|20)\d{2}\b",previous))==1:
            return re.sub(r"\b(?:19|20)\d{2}\b",replacement[1],previous)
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
        spec = intent(question)
        # A request for an explicitly labelled total is a lookup. A sum
        # across operands still needs a plan.
        if (re.search(r"\btotal\b",question,re.I) and not CALC_HINT.search(re.sub(r"\btotal\b","",question,flags=re.I))
                and not re.search(r"\b(?:combined|plus|and|across|together|add|calculate)\b",question,re.I)):
            return None, []
        if not CALC_HINT.search(question) or not self.llm.is_live or (spec and len(spec[1])==1 and not re.search(r"ratio|margin|sum|average",question,re.I)):
            return None, []
        try:
            r = self.llm.generate(CALC_PLAN.format(ops=", ".join(sorted(OPERATIONS)), question=question,
                                                   sources=format_sources(evidence)), json_mode=True, max_output_tokens=600)
            plan = r.json()
        except (LLMError, ValueError):
            return None, ["Calculation planning failed. Only directly supported facts can be returned."]
        if not isinstance(plan,dict) or not plan.get("needs_calculation"):
            return None, []
        try:
            ops = [Operand(label=str(o.get("label", "")), value=float(o["value"]), unit=str(o.get("unit") or ""),
                           source_id=str(o.get("source_id") or "")) for o in plan.get("operands", [])]
            ev = {f"S{i}": rc.chunk.text for i, rc in enumerate(evidence, 1)}
            if plan.get("operation")=="steps":
                res=calculate_steps(ops,plan.get("steps"),ev)
            else:
                res = calculate(plan.get("operation", ""), ops, evidence=ev, years=plan.get("years"))
        except (ArithmeticError, AttributeError, CalculationError, KeyError, TypeError, ValueError):
            return None, ["Calculation rejected because the proposed inputs were invalid."]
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
            doc = self.ws.docs.get(rc.chunk.doc_id)
            if not doc:
                continue
            for page in doc.pages[rc.chunk.page_start-1:rc.chunk.page_end]:
                if not page.is_visual and rc.chunk.content_type!="visual":
                    continue
                ref = f"{rc.chunk.doc_id}:{page.page}"
                if ref in refs or len(imgs)>=maxn:
                    continue
                try:
                    imgs.append(render_page_png(self.ws.pdf_path(rc.chunk.doc_id), page.page, dpi=dpi))
                    refs.append(ref)
                except (RuntimeError, OSError, ValueError):
                    log.info("Visual page unavailable")
        return imgs, refs

    def _finish(self, ans: Answer, text: str, evidence: list[RetrievedChunk]) -> Answer:
        cells_ok = None
        if self.llm.is_live and "|" in text:
            cells_ok = validate_markdown(text, evidence, self.ws.docs)
            if cells_ok is False:
                ans.status, ans.citations = "insufficient_evidence", []
                ans.answer = "The generated table could not be aligned with the cited rows and columns."
                ans.retrieval_debug.update(decision="citation_verification_failure",verification_failure="table_cell")
                return ans
        text = bind_formula(text, ans.calculation, evidence)
        rep = verify_citations(text, evidence, ans.calculation)
        strict = (self.llm.is_live or ans.retrieval_debug.get("statement_row")) and ans.task in ("qa","graph")
        # Keep grid headers attached to their validated cells. Prose recovery
        # splits by sentence and would otherwise destroy table alignment.
        if strict and cells_ok is not True and (rep.invalid_ids or rep.uncited_sentences or
                       any(row["missing_numbers"] or row["context_conflict"] or (not row["support"] and not row["verified_results"]) for row in rep.sentence_support)):
            subset=supported_subset(text,evidence,ans.calculation)
            if subset and subset.strip()!=text.strip():
                ans.retrieval_debug["partial"]=True
                ans.warnings.append("Only verified sentences are shown. Other claims lacked a matching source or figure.")
                text=subset
                rep=verify_citations(text,evidence,ans.calculation)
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
        elif not rep.valid_ids or (strict and (
                rep.invalid_ids or not rep.sentence_support or rep.uncited_numbers or
                re.sub(r"\[S\d+\]", "", text).rstrip(" *\n").endswith(":") or
                any(row["missing_numbers"] or row["context_conflict"] or (not row["support"] and not row["verified_results"]) for row in rep.sentence_support))):
            ans.retrieval_debug["decision"] = "citation_verification_failure"
            numerical=rep.uncited_numbers or any(row["missing_numbers"] for row in rep.sentence_support)
            ans.retrieval_debug["verification_failure"]="numerical" if numerical else "citation"
            ans.answer = ("I couldn’t verify the figures against the cited evidence." if numerical else
                          "I couldn’t verify the source citations for this answer.")
            ans.status, ans.citations = "insufficient_evidence", []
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
        selected=frozenset(self.ws.indexed_doc_ids() if doc_ids is None else set(doc_ids)&self.ws.indexed_doc_ids())
        if conversation is not None:
            if conversation.selection is not None and conversation.selection!=selected:
                conversation.turns.clear()
            conversation.selection=selected
        if not (conversation and conversation.turns) and re.fullmatch(
                r"(?:what about|how about|and) (?:it|that|them|(?:in )?\d{4})[?. ]*",question,re.I):
            ans.status,ans.answer="insufficient_evidence","Which subject and document should I use?"
            ans.retrieval_debug["decision"]="ambiguous_question"
            return ans
        query = self._rewrite(question, conversation)
        if query != question:
            ans.retrieval_debug["rewritten_query"] = query
        spec = intent(query) if task == "qa" and not content_types else None
        try:
            if task=="qa" and not content_types:
                structured=extract(self.ws, selected, query)
                if structured:
                    structured.timings_ms["total"]=round((time.perf_counter()-t0)*1000,1)
                    if conversation is not None and structured.status=="answered":
                        conversation.add("user",query)
                        conversation.add("assistant",structured.answer[:1000])
                    return structured
            direct = lookup(self.ws, doc_ids, spec) if spec else None
            if direct:
                row, answer, ans.calculation = direct
                ans.evidence = [row]
                ans.retrieval_debug.update(query=query,mode="statement",statement_row=row.chunk.text, generation="deterministic")
                self._finish(ans, answer, ans.evidence)
                ans.timings_ms["total"] = round((time.perf_counter()-t0)*1000, 1)
                if conversation is not None and ans.status=="answered":
                    conversation.add("user", query)
                    conversation.add("assistant", ans.answer)
                return ans
            visual_index=False
            candidates=[]
            if task=="graph":
                candidates,explicit=visual_candidates(self.ws,selected,query)
                # Requests with no topical restriction use the page index directly.
                generic=re.fullmatch(
                    r"(?:please )?(?:explain|describe|analyse|analyze|interpret) "
                    r"(?:(?:the|all|these|this|main|following) )*(?:graphs?|charts?|figures?|images?|plots?)"
                    r"(?: (?:and|or) (?:charts?|graphs?))?(?:[:,] .+)?[?.! ]*",query,re.I)
                visual_index=explicit or bool(generic)
            if visual_index:
                evidence=candidates
                dbg=dict(mode="visual_index",visual_candidates=len(candidates),candidates=[e.debug() for e in candidates])
            else:
                evidence, dbg = self.retrieve(query, doc_ids, content_types=content_types)
            parts=[p.strip() for p in re.split(r"(?<=\?)\s+|;\s+",query) if len(p.split())>=3][:4]
            if len(parts)>1 and task=="qa":
                groups=[]
                dbg["subqueries"]=[]
                for part in parts:
                    hits, trace=self.retrieve(part,doc_ids,final_k=3)
                    sufficient=self.sufficient(hits)[0]
                    dbg["subqueries"].append(dict(query=part, sufficient=sufficient, candidates=trace.get("candidates",[])))
                    if sufficient:
                        groups.append(hits)
                prioritized=[group[i] for i in range(3) for group in groups if len(group)>i]
                evidence=merge(prioritized,evidence,self.cfg["final_top_k"]+len(parts))
            dbg["query"] = query
            dbg["initial_sufficient"] = self.sufficient(evidence)[0]
            if (not visual_index and not dbg["initial_sufficient"]) or (spec and not all(
                    any(year in e.chunk.text for e in evidence[:2]) for year in spec[1])):
                retry = reformulate(query)
                more, details = self.retrieve(retry, doc_ids, content_types=content_types, final_k=self.cfg["final_top_k"]+2)
                dbg["retry"] = dict(details, query=retry)
                if self.sufficient(more)[0]:
                    evidence = merge(more, evidence, self.cfg["final_top_k"]+2)
        except (RuntimeError, OSError, ValueError) as exc:
            ans.status, ans.answer = "error", "Document retrieval failed. Please retry."
            ans.retrieval_debug.update(decision="retrieval_failure", error_type=type(exc).__name__)
            return ans
        ans.retrieval_debug.update(dbg)
        t_ret = time.perf_counter()
        ok, top = self.sufficient(evidence)
        if task=="graph":
            if not evidence and not ok and selected:
                ans.status="insufficient_evidence"
                ans.answer="No matching indexed figure was found. Specify a page or upload a clearer copy."
                ans.retrieval_debug["decision"]="no_visual_candidates"
                return ans
        ans.retrieval_debug["top_rerank_score"] = top
        ans.evidence = evidence
        if spec and not all(any(re.search(rf"\b{y}\b", e.chunk.text) for e in evidence) for y in spec[1]):
            ok = False
        if not ok:
            ans.retrieval_debug["decision"] = "insufficient_document_evidence" if evidence else "retrieval_failure"
            ans.status, ans.answer = "insufficient_evidence", INSUFFICIENT
            if selected and not any(p.text.strip() or p.tables or p.visual_description
                                    for d in selected for p in self.ws.docs[d].pages):
                ans.retrieval_debug["decision"]="extraction_failure"
                ans.answer="I could not extract readable evidence. Try a clearer copy or OCR."
            elif not evidence:
                ans.answer="No matching passages were retrieved. Check the document selection or rephrase the question."
                ans.warnings.append("No passages were retrieved. Check the selected documents or rephrase the question.")
            elif not spec or any(all(y in c.text for y in spec[1]) for d in selected for c in self.ws.chunks.get(d, [])):
                ans.retrieval_debug["decision"]="retrieval_failure"
                ans.warnings.append("The retrieved passages were below the relevance threshold.")
            ans.timings_ms = {"retrieval": (t_ret - t0) * 1000, "total": (time.perf_counter() - t0) * 1000}
            return ans
        if dbg.get("mode") == "exact_quote" and not self.llm.is_live:
            # Verbatim excerpt from the original page, including both sides of a chunk boundary.
            excerpt = re.sub(r"\s+", " ", evidence[0].chunk.text)
            excerpt = re.sub(r"\[S(\d+)\]", r"(S\1)", excerpt)
            self._finish(ans, f'[Offline extractive mode] “{excerpt}” [S1]', evidence)
            ans.retrieval_debug["generation"]="page_excerpt"
            ans.timings_ms["total"]=(time.perf_counter()-t0)*1000
            if conversation is not None:
                conversation.add("user",question)
                conversation.add("assistant",ans.answer)
            return ans
        calc, cw = self._calculation(query, evidence) if task!="graph" else (None,[])
        ans.warnings += cw
        ans.calculation = calc
        imgs, refs = self._page_images(evidence) if self.llm.is_live else ([], [])
        ans.retrieval_debug["page_images_sent"] = refs
        if task=="graph" and refs:
            # A live graph citation must resolve to a page actually rendered.
            evidence=[e for e in evidence if any(f"{e.chunk.doc_id}:{p}" in refs for p in range(e.chunk.page_start,e.chunk.page_end+1))]
            ans.evidence=evidence
            if visual_index and len({(e.chunk.doc_id,e.chunk.page_start) for e in candidates})>len(refs):
                ans.retrieval_debug["partial"]=True
                ans.warnings.append("Only the attached pages were analyzed. Use the figure inventory for remaining pages.")
        if task=="graph" and not refs and (self.llm.is_live or not any(e.chunk.content_type=="table" or
                e.chunk.metadata.get("described") or e.chunk.content_type=="text" for e in evidence)):
            ans.status="insufficient_evidence"
            ans.answer="The chart image could not be read. Please provide a clearer image or a table."
            ans.retrieval_debug["decision"]="extraction_failure"
            return ans
        visual_note=""
        if task=="graph":
            # Bind the supplied image order to the actual source IDs after filtering.
            labels=[]
            for idx,ref in enumerate(refs,1):
                d,pg=ref.rsplit(":",1)
                source_ids=[f"[S{i}]" for i,e in enumerate(evidence,1) if e.chunk.doc_id==d and e.chunk.page_start<=int(pg)<=e.chunk.page_end]
                labels.append(f"Image {idx} corresponds to page {pg} and sources {', '.join(source_ids)}.")
            visual_note="\n"+"\n".join(labels)+" Describe only visible series, units, axes and legends. Omit unreadable values. Do not use a table unless requested."
        try:
            r = self.llm.generate(qa_prompt(query, evidence, calc if calc and calc.get("used") else None,
                                            conversation.render() if conversation and query != question else "", len(imgs)),
                                  system=SYSTEM_QA+visual_note, images=imgs)
        except LLMError:
            ans.retrieval_debug["decision"] = "api_failure"
            ans.status, ans.answer = "error", "The language model request failed."
            return ans
        ans.usage = {"model": r.model, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                     "images": r.images_sent, "est_cost_usd": self.llm.estimate_cost(r)}
        ans.retrieval_debug["generation"] = r.model
        self._finish(ans, r.text, evidence)
        if ans.status=="answered" and dbg.get("subqueries"):
            cited={c.chunk_id for c in ans.citations}
            missing=[p["query"] for p in dbg["subqueries"] if not p["sufficient"] or not any(c["chunk_id"] in cited for c in p["candidates"])]
            if missing:
                ans.retrieval_debug.update(partial=True,uncovered=missing,decision="partial")
                ans.warnings.append("Missing separate citation coverage for " + " ".join(missing))
        if self.llm.is_live and task=="qa" and ans.status=="insufficient_evidence":
            self._recover(ans, query, doc_ids, content_types)
        ans.timings_ms = {"retrieval": round((t_ret - t0) * 1000, 1), **{k: round(v, 1) for k, v in dbg.get("timings_ms", {}).items()},
                          "llm": round(r.latency_ms, 1), "total": round((time.perf_counter() - t0) * 1000, 1)}
        if conversation is not None and ans.status=="answered":
            conversation.add("user", query if not conversation.turns or len(query)<400 else question)
            conversation.add("assistant", ans.answer)
        return ans

    def _recover(self, ans, query, doc_ids, content_types):
        """One regeneration only when a distinct, gated evidence set exists."""
        dbg=ans.retrieval_debug
        if "retry" in dbg or dbg.get("mode")=="exact_quote" or ans.calculation:
            return
        alternate=reformulate(query)
        try:
            more, info=self.retrieve(alternate, doc_ids, final_k=self.cfg["final_top_k"]+2,
                                     content_types=content_types)
        except (ValueError, OSError, RuntimeError):
            dbg["retry"]={"decision":"retrieval_failure"}
            return
        dbg["retry"]=dict(info,query=alternate)
        combined=merge(ans.evidence,more,self.cfg["final_top_k"]+2)
        combined+=enrich(combined,self.ws.chunks)
        if not self.sufficient(combined)[0] or not ({r.chunk.chunk_id for r in combined} -
                                                   {r.chunk.chunk_id for r in ans.evidence}):
            return
        imgs,refs=self._page_images(combined)
        try:
            response=self.llm.generate(qa_prompt(query,combined,n_images=len(imgs)),system=SYSTEM_QA,images=imgs)
        except LLMError:
            dbg["retry"]["decision"]="api_failure"
            ans.warnings.append("The additional evidence could not be checked because the model request failed.")
            return
        candidate=Answer(ans.question,"","answered",evidence=combined)
        self._finish(candidate,response.text,combined)
        dbg["retry"]["decision"]=candidate.retrieval_debug["decision"]
        for key,value in [("input_tokens",response.input_tokens),("output_tokens",response.output_tokens),
                          ("images",response.images_sent)]:
            ans.usage[key]+=value
        price=self.llm.estimate_cost(response)
        if price is not None and ans.usage.get("est_cost_usd") is not None:
            ans.usage["est_cost_usd"]+=price
        if candidate.status=="answered":
            dbg["first_decision"]=dbg["decision"]
            dbg.update(candidate.retrieval_debug,page_images_sent=refs)
            ans.answer,ans.status,ans.evidence=candidate.answer,candidate.status,combined
            ans.citations,ans.warnings=candidate.citations,candidate.warnings

    # ------------------------------------------------------------------ summarisation
    def summarize(self, doc_ids: Optional[set[str]] = None, kind: str = "short", section: str = "") -> Answer:
        t0 = time.perf_counter()
        doc_ids = set(self.ws.indexed_doc_ids() if doc_ids is None else doc_ids) & self.ws.indexed_doc_ids()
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
                             if c.content_type in {"text", "table"}]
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
                    used += sec
                except LLMError as e:
                    ans.warnings.append("A summary section could not be generated.")
        if not partials:
            ans.status, ans.answer = "error", "Summarisation failed."
            ans.retrieval_debug["decision"]="api_failure" if ans.warnings else "extraction_failure"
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
                ans.warnings.append("The combined summary failed. Showing verified sections.")
        if self.llm.is_live:
            final,used,dropped=supported_summary(final,used)
            ans.retrieval_debug["unverified_lines"]=dropped
            if dropped:
                ans.warnings.append("Unverified summary lines were omitted. Source excerpts are used when no generated line passes.")
            if not used:
                ans.status="insufficient_evidence"
                ans.retrieval_debug["decision"]="summary_verification_failure"
                final="No summary claims could be verified."
        ans.answer = final
        ans.evidence = used
        ans.citations = build_citations(used, [f"S{i}" for i in range(1, len(used) + 1)], excerpt_chars=300)
        ans.timings_ms = {"total": round((time.perf_counter() - t0) * 1000, 1)}
        ans.retrieval_debug["n_sections_summarised"] = len(partials)
        return ans

    # ------------------------------------------------------------------ comparison
    def compare(self, aspect: str, doc_ids: Optional[set[str]] = None, per_doc_k: int = 4) -> Answer:
        t0 = time.perf_counter()
        doc_ids = sorted(set(self.ws.indexed_doc_ids() if doc_ids is None else doc_ids) & self.ws.indexed_doc_ids())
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
            if ok:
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
        if type(self.llm) is MockLLM and not self.llm.scripted:
            excerpts = comparison_excerpts(aspect, evidence)
            text = "[Offline source excerpts]\n" + "\n".join(excerpts) if len(excerpts) >= 2 else INSUFFICIENT
            self._finish(ans, text, evidence)
        else:
            try:
                r = self.llm.generate(prompt, system=SYSTEM_QA)
            except LLMError as e:
                ans.status, ans.answer = "error", str(e)
                return ans
            ans.usage = {"model": r.model, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens}
            self._finish(ans, r.text, evidence)
        covered = {c.doc_id for c in ans.citations}
        if ans.status == "answered" and covered != set(doc_ids):
            ans.retrieval_debug["partial"] = True
            ans.warnings.append("Some selected documents lack cited evidence for this comparison.")
            if len(covered) < 2:
                ans.status, ans.answer, ans.citations = "insufficient_evidence", INSUFFICIENT, []
                ans.retrieval_debug["decision"] = "incomplete_comparison"
        ans.timings_ms = {"total": round((time.perf_counter() - t0) * 1000, 1)}
        return ans

    # ------------------------------------------------------------------ graphs & tables
    def analyse_graph(self, question: str, doc_ids: Optional[set[str]] = None,
                      conversation: Optional[Conversation] = None) -> Answer:
        ans = self.ask(question, doc_ids, conversation, task="graph", content_types={"visual"})
        if not ans.retrieval_debug.get("page_images_sent") and not self.llm.is_live:
            ans.retrieval_debug["visual_processing"]="unavailable"
            if re.search(r"trend|explain|estimate|values?|compare|axis|legend",question,re.I):
                ans.status="insufficient_evidence"
                ans.answer="Visual analysis is unavailable. Use the figure inventory to locate the relevant pages."
                ans.retrieval_debug["decision"]="visual_unavailable"
                ans.citations=[]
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
        return plan(message,len(self.ws.indexed_doc_ids())).task

    def summary_kind(self, message: str) -> tuple[str, str]:
        m = message.lower()
        kind = ("executive" if "executive" in m else "detailed" if "detail" in m else
                "key_points" if re.search(r"key (points|findings)|important points|bullet", m) else
                "chapter" if "chapter" in m else "short")
        sec = re.search(r"(?:section|chapter|part)\s+(?:on|about|of)?\s*[\"']?([^\"'?]+)", message, re.I)
        return kind, (sec.group(1).strip() if sec and kind != "chapter" else "")
