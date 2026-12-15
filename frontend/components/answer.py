"""Rendering of one assistant answer: text, calculation, tables, page previews and collapsible evidence."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from docwise.preprocessing.tables import parse_number


def _calc_box(calc: dict) -> None:
    if not calc:
        return
    if not calc.get("used"):
        st.markdown(f"<div class='dw-warn'>A calculation was proposed but not used: operands could not be verified "
                    f"in the evidence.</div>", unsafe_allow_html=True)
        return
    ops = " · ".join(f"{html.escape(str(o['label']))} = {o['value']} {html.escape(str(o.get('unit') or ''))} "
                     f"({html.escape(str(o.get('source_id', '')))}{' ✓' if o.get('verified') else ''})" for o in calc.get("operands", []))
    st.markdown(f"<div class='dw-calc'><div class='h'>Calculation (Python, validated)</div>"
                f"{html.escape(calc['formula'])}<br><b>{html.escape(calc['calculation'])}</b>"
                f"<div class='dw-sub'>{ops}</div></div>", unsafe_allow_html=True)


def _table_with_chart(md_rows: list, header: list, key: str) -> None:
    width=max([len(header),*(len(row) for row in md_rows)])
    names=[]
    for i in range(width):
        name=header[i] if i<len(header) and header[i] else f"Column {i+1}"
        while name in names:name+="*"
        names.append(name)
    df = pd.DataFrame([row+[""]*(width-len(row)) for row in md_rows],columns=names)
    st.caption(f"{len(df)} rows · {len(names)} columns · scroll to view all cells")
    # Spreadsheet programs can execute untrusted PDF cells as formulas.
    st.download_button("Download complete table",df.to_json(orient="split",force_ascii=False,index=False),file_name="table.json",mime="application/json",key=f"download_{key}")
    st.dataframe(df, width="stretch", hide_index=True)
    # optional quick chart for numeric tables (values are the extracted cell values, not estimates)
    if len(df.columns) >= 2 and len(df) >= 2 and "Source" not in df.columns:
        num = df.iloc[:, 1:].map(lambda c: parse_number(str(c)))
        numeric_cols = [c for c in num.columns if num[c].notna().mean() > 0.7]
        if numeric_cols and st.toggle("Plot numeric columns", key=f"plot_{key}"):
            chart = num[numeric_cols].copy()
            chart.index = df.iloc[:, 0].astype(str)
            st.bar_chart(chart)


def render_answer(msg: dict, client, idx: int, show_tech: bool = False) -> None:
    status = msg.get("status")
    st.markdown(msg.get("answer", ""))
    _calc_box(msg.get("calculation"))
    for w in msg.get("warnings", []):
        st.markdown(f"<div class='dw-warn'>⚠ {html.escape(w)}</div>", unsafe_allow_html=True)

    for t_i, t in enumerate(msg.get("tables") or []):
        where = f" · page {t['page']}" if t.get("page") else ""
        st.markdown(f"**{t.get('filename', '')}{where}** "
                    f"{'· ' + t['units'] if t.get('units') else ''}")
        if t.get("caption"):
            st.caption(t["caption"][:200])
        _table_with_chart(t["rows"], t["header"], f"{idx}_{t_i}")

    cits = msg.get("citations") or []
    if cits and status == "answered":
        with st.expander(f"Supporting evidence · {len(cits)} source(s)"):
            for c in cits:
                pg = c["page_start"] if c["page_start"] == c["page_end"] else f"{c['page_start']}-{c['page_end']}"
                st.markdown(f"<span class='dw-badge'>{c['source_id']}</span> **{html.escape(c['filename'])}** · page {pg} · "
                            f"{c['content_type']}", unsafe_allow_html=True)
                if c.get("table_markdown"):
                    st.markdown(c["table_markdown"])
                else:
                    st.markdown("> " + c["excerpt"][:700].replace("\n", "\n> "))
                if (len(cits)<=4 and c["content_type"] in ("visual", "table")) or st.session_state.get("always_preview"):
                    try:
                        st.image(client.page_image(c["doc_id"], c["page_start"]), width=360,
                                 caption=f"Original page {c['page_start']}")
                    except Exception:  # noqa: BLE001
                        st.caption("page preview unavailable")
                elif st.button("Show page preview", key=f"pv_{idx}_{c['source_id']}"):
                    st.image(client.page_image(c["doc_id"], c["page_start"]), width=360)
    if show_tech and msg.get("evidence"):
        with st.expander("Technical view: retrieval & reranking"):
            rd = msg.get("retrieval_debug", {})
            st.caption(f"mode={rd.get('mode')} · embedding={rd.get('embedding')} · rerank={rd.get('rerank')} · "
                       f"top cross-encoder logit={rd.get('top_rerank_score')} · timings={msg.get('timings_ms')}")
            if rd.get("rewritten_query"):
                st.caption(f"follow-up rewritten as: {rd['rewritten_query']}")
            st.dataframe(pd.DataFrame([{k: e.get(k) for k in ("rank", "doc", "page", "type", "dense_rank", "bm25_rank",
                                                                "rrf_score", "rerank_score")} for e in msg["evidence"]]),
                         hide_index=True, width="stretch")
            cc = rd.get("citation_check")
            if cc:
                st.caption(f"citation check: valid={cc['valid_ids']} invalid={cc['invalid_ids']} "
                           f"mean lexical support={cc['mean_lexical_support']}")
            if msg.get("usage"):
                st.caption(f"LLM usage: {msg['usage']}")
