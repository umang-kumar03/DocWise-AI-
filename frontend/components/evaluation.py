"""Model Performance & Evaluation panel. Shows ONLY saved results; pending experiments are labelled NOT RUN."""
from __future__ import annotations

import pandas as pd
import streamlit as st

KEY_TABLES = [
    ("qasper_retrieval_test", "QASPER test (held-out) · research papers"),
    ("finqa_retrieval_test", "FinQA test · financial reports (text + table rows)"),
    ("tatqa_retrieval_test", "TAT-QA test · tables + text"),
    ("realworld_retrieval_test", "Real-world PDFs · held-out documents"),
]


def _fmt(df: pd.DataFrame, cols):
    cols = [c for c in cols if c in df.columns]
    return df[cols].style.format({c: "{:.3f}" for c in cols if c not in ("method", "chunking", "n_queries")})


def compact(results: dict) -> None:
    summ = results.get("summaries", {})
    data = summ.get("qasper_retrieval_test") or summ.get("finqa_retrieval_test")
    if not data:
        st.caption("No saved experiment results found in experiments/results/.")
        return
    df = pd.DataFrame(data)
    st.caption("Held-out QASPER test · retrieval" + (f" · n={int(df.n_queries.iloc[0])}" if "n_queries" in df else ""))
    st.dataframe(df[[c for c in ("method", "r@5", "mrr", "retrieval_ms", "rerank_ms") if c in df]].round(3),
                 hide_index=True, width="stretch")
    final = results.get("final_configuration")
    if final:
        st.caption(f"Selected: {final.get('summary', '')}")
    st.caption("Measured on CPU. Live-LLM experiments without results are marked NOT RUN.")


def full(results: dict) -> None:
    st.subheader("Model Performance & Evaluation")
    live = results.get("limited_live")
    if live:
        st.markdown("**Live pilot · Gemini 3.1 Flash-Lite + BM25**")
        st.caption("The pilot used keyword retrieval and optional page images. Errors are excluded from scores. "
                   "A page hit means the reference page fell within a cited range.")
        records = []
        for key, name in (("extra_", "Additional PDFs"), ("rw_", "Original test subset")):
            x = live[key]
            records.append({"Set": name, "Attempted": x["attempted"], "Errors": x["errors"],
                            "Page hits / answered positives": f"{x['page_hits']}/{x['answered_positives']}",
                            "Correct refusals / negatives": f"{x['correct_refusals']}/{x['unanswerable_completed']}",
                            "Token F1": x["token_f1_all_completed_positives"]})
        st.dataframe(pd.DataFrame(records).round(3), hide_index=True, width="stretch")
    st.caption("The following archived results and experiment statuses describe the original configuration.")
    replay = results.get("gate_replay", {}).get("test")
    if replay:
        st.markdown("**QASPER refusal trade-off**")
        st.caption("Archived test scores. The stricter threshold was selected on development data. The first row remains the default.")
        st.dataframe(pd.DataFrame(replay), hide_index=True, width="stretch")
    extra = results.get("extra_bm25")
    if extra:
        st.caption(f"Additional BM25 extractive check · {len(extra)} questions · "
                   f"{sum(r['page_hit'] for r in extra)} page-range hits · "
                   f"{sum(r['status'] == 'insufficient_evidence' for r in extra)} refusals. No Gemini calls.")
    final = results.get("final_configuration")
    if final:
        st.markdown(f"**Selected configuration:** {final.get('summary')}  \n{final.get('reason', '')}")
    status = results.get("experiment_status", {})
    if status:
        st.markdown("**Experiment status**")
        st.dataframe(pd.DataFrame(status.get("experiments", [])), hide_index=True, width="stretch")
    summ = results.get("summaries", {})
    for key, title in KEY_TABLES:
        if key in summ:
            rows = summ[key]
            n = rows[0].get("n_queries") if rows else None
            st.markdown(f"**{title}**  ·  n = {n} questions per method")
            st.dataframe(pd.DataFrame(summ[key]).round(3), hide_index=True, width="stretch")
    ch = [k for k in summ if k.startswith("qasper_chunking")]
    for k in ch:
        st.markdown("**Chunking comparison (QASPER dev)**")
        st.dataframe(pd.DataFrame(summ[k]).round(3), hide_index=True, width="stretch")
    if "calculator_validation" in summ:
        st.markdown("**Safe calculator validation (gold programs / derivations)**")
        st.dataframe(pd.DataFrame(summ["calculator_validation"]).round(3), hide_index=True)
    thr = results.get("sufficiency_threshold")
    if thr:
        st.markdown(f"**Evidence-sufficiency gate:** threshold {thr['threshold']} on the max cross-encoder logit "
                    f"(dev AUC {thr.get('dev_auc', float('nan')):.3f}"
                    + (f", test balanced acc. {thr['test']['balanced_accuracy']:.3f}" if 'test' in thr else "") + ")")
    pending = [k for k, m in results.get("meta", {}).items() if m.get("status") == "NOT RUN"]
    if pending:
        st.markdown("**Not run:** " + ", ".join(f"<span class='dw-pending'>{p}</span>" for p in pending),
                    unsafe_allow_html=True)
    st.caption("Limitations: CPU-only runs; sample sizes shown per table; LLM answer-quality metrics require a Gemini key. "
               "See docs/evaluation_report.md.")
