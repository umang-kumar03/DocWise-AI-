"""Generate three static HTML mockups (Options A/B/C) of the single DocWise AI workspace.

Every option shows the same six states:
  1. empty   - no documents uploaded
  2. docs    - multiple documents uploaded / indexing
  3. chat    - question-answer conversation
  4. table   - answer with a table + chart + calculation
  5. evidence- supporting evidence expanded
  6. eval    - Model Performance & Evaluation section expanded

All document names, numbers and answers in the mockups are ILLUSTRATIVE placeholder
content for layout review only. They are not real outputs or measured results.

Run:  python ui_mockups/build_mockups.py
"""
from pathlib import Path

OUT = Path(__file__).parent

STATES = [
    ("empty", "1 · Empty upload"),
    ("docs", "2 · Multiple documents"),
    ("chat", "3 · Q&A conversation"),
    ("table", "4 · Table / chart answer"),
    ("evidence", "5 · Evidence expanded"),
    ("eval", "6 · Evaluation expanded"),
]

DOCS = [
    ("Company_Annual_Report_2025.pdf", "212 pages", "8.4 MB", "Indexed"),
    ("Transformer_Paper.pdf", "15 pages", "2.1 MB", "Indexed"),
    ("Insurance_Policy_Wording.pdf", "38 pages", "1.2 MB", "Indexing 64%"),
]

ACTIONS = ["Ask PDF", "Summarize", "Compare PDFs", "Analyse Graph", "Extract Table"]

SVG_CHART = """
<svg viewBox="0 0 320 150" class="chart" role="img" aria-label="sample bar chart">
  <line x1="40" y1="120" x2="310" y2="120" stroke="#c9d1dd"/>
  <line x1="40" y1="20" x2="40" y2="120" stroke="#c9d1dd"/>
  <rect x="60"  y="96" width="34" height="24" fill="#9fb3d1"/>
  <rect x="120" y="84" width="34" height="36" fill="#9fb3d1"/>
  <rect x="180" y="64" width="34" height="56" fill="#9fb3d1"/>
  <rect x="240" y="38" width="34" height="82" fill="#1f3a68"/>
  <text x="77" y="136" font-size="10" text-anchor="middle" fill="#556">2022</text>
  <text x="137" y="136" font-size="10" text-anchor="middle" fill="#556">2023</text>
  <text x="197" y="136" font-size="10" text-anchor="middle" fill="#556">2024</text>
  <text x="257" y="136" font-size="10" text-anchor="middle" fill="#556">2025</text>
  <text x="77" y="91" font-size="9" text-anchor="middle" fill="#334">100</text>
  <text x="137" y="79" font-size="9" text-anchor="middle" fill="#334">150</text>
  <text x="197" y="59" font-size="9" text-anchor="middle" fill="#334">232</text>
  <text x="257" y="33" font-size="9" text-anchor="middle" fill="#334">240</text>
  <text x="12" y="70" font-size="9" fill="#556" transform="rotate(-90 12 70)">₹ crore</text>
</svg>"""


def sidebar(state, variant):
    has_docs = state != "empty"
    docs_html = ""
    if has_docs:
        for i, (n, p, s, st) in enumerate(DOCS):
            cls = "ok" if st == "Indexed" else "busy"
            checked = "checked" if i < 2 else ""
            docs_html += f"""
            <div class="doc">
              <input type="checkbox" {checked}>
              <div class="doc-meta"><div class="doc-name">{n}</div>
              <div class="doc-sub">{p} · {s} · <span class="st {cls}">{st}</span></div></div>
              <button class="x" title="Remove">×</button>
            </div>"""
        stats = '<div class="stats">3 docs · 265 pages · 1,842 chunks · 41 tables · 17 charts</div>'
    else:
        docs_html = '<div class="muted small">No documents yet.</div>'
        stats = ""
    eval_open = "open" if state == "eval" else ""
    eval_body = """
      <table class="mini">
        <tr><th>Retriever</th><th>R@5</th><th>MRR</th><th>ms</th></tr>
        <tr><td>BM25</td><td>0.xx</td><td>0.xx</td><td>x</td></tr>
        <tr><td>MiniLM dense</td><td>0.xx</td><td>0.xx</td><td>x</td></tr>
        <tr><td>BGE dense</td><td>0.xx</td><td>0.xx</td><td>x</td></tr>
        <tr><td>Hybrid RRF</td><td>0.xx</td><td>0.xx</td><td>x</td></tr>
        <tr class="sel"><td>Hybrid + rerank</td><td>0.xx</td><td>0.xx</td><td>x</td></tr>
      </table>
      <div class="small muted">Values come from saved result files. Experiments not run are shown as <span class="badge pending">NOT RUN</span>.</div>
      <a class="small link">Open full evaluation →</a>
    """
    return f"""
    <aside class="sidebar">
      <div class="brand"><span class="logo">◆</span> DocWise AI</div>
      <button class="primary wide">＋ Upload PDFs</button>
      <div class="drop small muted">or drag & drop · max 50 MB each</div>
      <div class="section-title">Documents</div>
      {docs_html}
      {stats}
      <button class="ghost wide">⟲ New conversation</button>
      <details {eval_open}><summary>Model Performance & Evaluation</summary>{eval_body}</details>
      <details><summary>About Project</summary><div class="small muted">Hybrid RAG · MiniLM / BGE · BM25 · RRF · cross-encoder · Gemini Flash.</div></details>
    </aside>"""


def chat_body(state):
    if state == "empty":
        return """
        <div class="empty">
          <div class="empty-icon">⬆</div>
          <h1>Ask anything about your documents</h1>
          <p class="muted">Upload one or more PDFs — reports, papers, notes, policies — and DocWise AI answers with page-level citations.</p>
          <div class="dropzone">Drop PDFs here or <b>browse files</b></div>
          <p class="small muted">Document text and selected page images may be sent to the configured LLM provider.</p>
        </div>"""
    if state == "docs":
        return f"""
        <div class="welcome">
          <h2>2 documents selected</h2>
          <p class="muted">Company_Annual_Report_2025.pdf, Transformer_Paper.pdf are ready. Insurance_Policy_Wording.pdf is still indexing.</p>
          <div class="progress"><div style="width:64%"></div></div>
          <div class="small muted">Indexing Insurance_Policy_Wording.pdf · page 24 / 38 · tables 6 · charts 1</div>
          <div class="suggest">Try: “Summarize the annual report”, “What dataset does the paper use?”</div>
        </div>"""
    user1 = '<div class="msg user">What is the total revenue growth from 2022 to 2025?</div>'
    calc = """
      <div class="calc"><div class="calc-h">Calculation (Python, validated)</div>
      Revenue growth = ((240 − 100) / 100) × 100 = <b>140%</b>
      <div class="small muted">Inputs: ₹100 crore (FY2022, p.14) · ₹240 crore (FY2025, p.14) · units match</div></div>"""
    ans_text = """<p>Revenue grew from <b>₹100 crore</b> in FY2022 to <b>₹240 crore</b> in FY2025 <span class="cite">[Annual Report, p.14]</span>.</p>"""
    table = """
      <table class="ans-table"><tr><th>Year</th><th>Revenue (₹ crore)</th><th>Source</th></tr>
      <tr><td>FY2022</td><td>100</td><td>p.14, Table 3</td></tr>
      <tr><td>FY2023</td><td>150</td><td>p.14, Table 3</td></tr>
      <tr><td>FY2024</td><td>232</td><td>p.14, Table 3</td></tr>
      <tr><td>FY2025</td><td>240</td><td>p.14, Table 3</td></tr></table>"""
    ev_open = "open" if state == "evidence" else ""
    evidence = f"""
      <details class="evidence" {ev_open}><summary>Supporting evidence · 3 sources</summary>
        <div class="ev"><div class="ev-h">Company_Annual_Report_2025.pdf · page 14 · table</div>
          <div class="ev-t">Table 3: Five-year financial highlights (₹ crore) — Revenue from operations: 100 · 150 · 232 · 240 …</div></div>
        <div class="ev"><div class="ev-h">Company_Annual_Report_2025.pdf · page 15 · chart</div>
          <div class="pagethumb">page preview</div><div class="ev-t">Bar chart “Revenue trend”; values read from data labels (exact).</div></div>
        <details class="tech"><summary class="small">Technical view</summary>
          <div class="small mono">hybrid RRF k=60 · BM25 rank 1 · BGE rank 2 · rerank score 7.91 · chunk c_0412</div></details>
      </details>"""
    followups = '<div class="chips small"><span>How much did it increase vs FY2024?</span><span>Show profit margin</span></div>'
    if state == "chat":
        ans = f'<div class="msg ai">{ans_text}{calc}{evidence}{followups}</div>'
        user2 = '<div class="msg user">How much did it increase compared to the previous year?</div>'
        ans2 = '<div class="msg ai"><div class="typing"><span></span><span></span><span></span></div> <span class="small muted">Retrieving fresh evidence…</span></div>'
        return user1 + ans + user2 + ans2
    if state in ("table", "evidence"):
        ans = f'<div class="msg ai">{ans_text}{table}<div class="chart-wrap">{SVG_CHART}<div class="small muted">Chart re-plotted from extracted table values</div></div>{calc}{evidence}{followups}</div>'
        return user1 + ans
    if state == "eval":
        return user1 + f'<div class="msg ai">{ans_text}{calc}{evidence}</div>'
    return ""


def input_bar(state):
    chips = "".join(f"<button class='chip'>{a}</button>" for a in ACTIONS)
    dis = "disabled" if state == "empty" else ""
    return f"""
    <div class="composer">
      <div class="chips">{chips}</div>
      <div class="inputrow"><input {dis} placeholder="Ask a question about the selected documents…"><button class="send">➤</button></div>
    </div>"""


def eval_panel(state):
    if state != "eval":
        return ""
    return """
    <div class="eval-panel">
      <div class="eval-h">Model Performance & Evaluation <span class="small muted">(measured results only)</span></div>
      <div class="eval-grid">
        <div><div class="k">Models</div>MiniLM-L6 · BGE-base · ms-marco cross-encoder · Gemini Flash</div>
        <div><div class="k">Datasets</div>FinQA · QASPER · TAT-QA · ChartQA · 21 real PDFs</div>
        <div><div class="k">Selected config</div>recursive-512 · hybrid RRF · rerank top-20→5</div>
        <div><div class="k">Live LLM experiments</div><span class="badge pending">NOT RUN</span> (no API key)</div>
      </div>
      <div class="small muted">Numbers shown as 0.xx in this mockup are placeholders — the app reads them from experiments/results/*.csv.</div>
    </div>"""


CSS_COMMON = """
*{box-sizing:border-box} body{margin:0;font-family:Inter,'Segoe UI',system-ui,sans-serif;color:#1b2333;background:#eef1f5}
.statebar{display:flex;gap:6px;padding:10px 16px;background:#fff;border-bottom:1px solid #dde3ea;flex-wrap:wrap;align-items:center}
.statebar b{margin-right:10px}.statebar a{padding:5px 10px;border-radius:6px;background:#eef1f5;color:#1f3a68;text-decoration:none;font-size:13px}
.statebar a.on{background:#1f3a68;color:#fff}.mock-note{margin-left:auto;font-size:12px;color:#8a6d00;background:#fff6d6;padding:4px 8px;border-radius:6px}
.state{display:none}.state.on{display:block}
.frame{display:flex;height:760px;max-width:1360px;margin:16px auto;background:#fff;border:1px solid #dde3ea;overflow:hidden}
.small{font-size:12px}.muted{color:#6b778c}.mono{font-family:ui-monospace,Menlo,monospace}
button{font:inherit;cursor:pointer}.wide{width:100%}
.primary{background:#1f3a68;color:#fff;border:0;padding:9px;border-radius:8px}
.ghost{background:transparent;border:1px solid #d5dce6;padding:8px;border-radius:8px;color:#1f3a68;margin-top:10px}
.section-title{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#8592a6;margin:16px 0 6px}
.doc{display:flex;gap:8px;align-items:flex-start;padding:7px 6px;border-radius:8px}.doc:hover{background:#eef2f7}
.doc-name{font-size:13px;font-weight:500;word-break:break-all}.doc-sub{font-size:11px;color:#7a8699}
.x{border:0;background:none;color:#99a;margin-left:auto}.st.ok{color:#1d7a46}.st.busy{color:#b06a00}
.stats{font-size:11px;color:#6b778c;padding:6px;background:#f3f5f8;border-radius:6px;margin-top:6px}
details{margin-top:10px;font-size:13px}summary{cursor:pointer;color:#1f3a68;font-weight:500}
table{border-collapse:collapse}.mini{width:100%;font-size:11px;margin:8px 0}.mini th,.mini td{padding:3px 4px;border-bottom:1px solid #e6eaf0;text-align:left}
.mini tr.sel td{background:#e8eefb;font-weight:600}
.badge{font-size:10px;padding:2px 6px;border-radius:4px}.badge.pending{background:#fde8e8;color:#a32020}
.link{color:#1f3a68;cursor:pointer}
.main{flex:1;display:flex;flex-direction:column;min-width:0}
.thread{flex:1;overflow:auto;padding:24px}
.msg{margin:0 0 16px;line-height:1.5;font-size:14px}
.msg.user{background:#1f3a68;color:#fff;padding:10px 14px;border-radius:14px 14px 4px 14px;margin-left:auto;max-width:70%;width:fit-content}
.msg.ai{max-width:100%}
.cite{font-size:11px;background:#e8eefb;color:#1f3a68;padding:1px 6px;border-radius:4px}
.calc{background:#f6f8fb;border-left:3px solid #1f3a68;padding:10px 12px;margin:10px 0;border-radius:4px;font-family:ui-monospace,Menlo,monospace;font-size:13px}
.calc-h{font-family:Inter,sans-serif;font-size:11px;color:#6b778c;text-transform:uppercase;margin-bottom:4px}
.ans-table{margin:10px 0;font-size:13px}.ans-table th,.ans-table td{border:1px solid #e1e6ee;padding:6px 10px}.ans-table th{background:#f3f5f8}
.chart-wrap{margin:8px 0}.chart{width:320px;height:150px;background:#fff;border:1px solid #eef}
.evidence{border:1px solid #e3e8ef;border-radius:8px;padding:8px 12px}
.ev{border-top:1px solid #eef1f5;padding:8px 0}.ev-h{font-size:12px;font-weight:600;color:#1f3a68}.ev-t{font-size:13px;color:#3b4658}
.pagethumb{width:90px;height:116px;background:repeating-linear-gradient(#f4f6f9 0 8px,#e9edf3 8px 10px);border:1px solid #dde3ea;font-size:10px;color:#889;display:flex;align-items:flex-end;justify-content:center;float:right;margin-left:10px}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}.chips span{background:#f1f4f8;padding:4px 10px;border-radius:14px;color:#1f3a68}
.chip{border:1px solid #d5dce6;background:#fff;border-radius:16px;padding:4px 12px;font-size:12px;color:#1f3a68}
.composer{padding:12px 24px 18px;border-top:1px solid #eef1f5}
.inputrow{display:flex;gap:8px;margin-top:6px}.inputrow input{flex:1;padding:12px 14px;border:1px solid #d5dce6;border-radius:12px;font:inherit}
.send{background:#1f3a68;color:#fff;border:0;border-radius:10px;width:44px}
.empty{text-align:center;max-width:560px;margin:90px auto}.empty-icon{font-size:34px;color:#1f3a68}
.dropzone{border:2px dashed #c3cddb;border-radius:14px;padding:38px;margin:20px 0;color:#4a5670;background:#fafbfd}
.welcome{max-width:640px;margin:60px auto}.progress{height:6px;background:#e6ebf2;border-radius:4px;overflow:hidden;margin:12px 0 4px}.progress div{height:100%;background:#1f3a68}
.suggest{margin-top:18px;color:#1f3a68;font-size:13px}
.typing span{display:inline-block;width:6px;height:6px;background:#9aa8bf;border-radius:50%;margin-right:3px}
.eval-panel{margin:0 24px 12px;border:1px solid #d8e0ec;border-radius:10px;padding:12px;background:#fbfcfe}
.eval-h{font-weight:600;color:#1f3a68;margin-bottom:8px}.eval-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;font-size:12px;margin-bottom:6px}.k{font-size:10px;text-transform:uppercase;color:#8592a6}
"""

THEMES = {
    "A": ("Option A — Premium ChatGPT-style workspace", """
.sidebar{width:270px;background:#f7f8fa;border-right:1px solid #e6eaf0;padding:16px;overflow:auto}
.brand{font-weight:700;font-size:18px;color:#1f3a68;margin-bottom:14px}.logo{color:#1f3a68}
.thread{max-width:820px;width:100%;margin:0 auto}.composer{max-width:820px;width:100%;margin:0 auto;border:0}
.inputrow input{border-radius:24px;box-shadow:0 2px 10px rgba(20,40,80,.06)}.send{border-radius:50%}
.drop{text-align:center;margin:4px 0}
""", "single"),
    "B": ("Option B — NotebookLM-inspired document workspace", """
body{background:#f1f3f6}.frame{border-radius:16px;gap:0}
.sidebar{width:300px;background:#fff;border-right:1px solid #e6eaf0;padding:18px;overflow:auto}
.brand{font-weight:700;font-size:18px;color:#1f3a68;margin-bottom:14px}
.doc{border:1px solid #edf0f4;margin-bottom:6px}
.rightpanel{width:300px;border-left:1px solid #e6eaf0;background:#fafbfc;padding:16px;overflow:auto;font-size:13px}
.rp-h{font-weight:600;color:#1f3a68;margin-bottom:8px}
.msg.ai{background:#f7f9fc;border:1px solid #edf0f5;border-radius:12px;padding:12px 14px}
.drop{text-align:center;margin:4px 0}
""", "three"),
    "C": ("Option C — Minimal enterprise document workspace", """
body{background:#e9ecf1}.frame{flex-direction:column;border-radius:0}
.topbar{height:48px;background:#1f3a68;color:#fff;display:flex;align-items:center;padding:0 16px;gap:16px;font-size:14px}
.topbar .brand{font-weight:700}.topbar .sp{margin-left:auto;font-size:12px;opacity:.8}
.body{display:flex;flex:1;min-height:0}
.sidebar{width:250px;background:#fbfbfc;border-right:1px solid #dfe3e9;padding:12px;overflow:auto;font-size:13px}
.sidebar .brand{display:none}.primary,.ghost,.chip,.inputrow input,.send,.msg.user,.evidence,.calc,.dropzone{border-radius:3px!important}
.msg.user{background:#eef2f8;color:#1b2333;border:1px solid #d6deea;margin-left:0;max-width:100%;width:100%}
.msg.ai{border-left:3px solid #1f3a68;padding-left:12px}
.drop{text-align:left;margin:4px 0}
""", "enterprise"),
}


def page(opt):
    title, css, layout = THEMES[opt]
    tabs = "".join(f'<a href="#{k}" data-s="{k}">{lbl}</a>' for k, lbl in STATES)
    states = ""
    for k, _ in STATES:
        main = f'<main class="main">{eval_panel(k)}<div class="thread">{chat_body(k)}</div>{input_bar(k)}</main>'
        if layout == "three":
            rp = ""
            if k not in ("empty",):
                rp = """<aside class="rightpanel"><div class="rp-h">Sources & notes</div>
                <div class="small muted">Pinned evidence, extracted tables and page previews for the current answer appear here.</div>
                <div class="ev"><div class="ev-h">Annual Report · p.14 · Table 3</div><div class="ev-t">Five-year financial highlights</div></div>
                <div class="ev"><div class="ev-h">Annual Report · p.15 · Chart</div><div class="pagethumb">page</div></div>
                <div class="rp-h" style="margin-top:16px">Document guide</div><div class="small muted">Auto-generated short summary of the selected sources.</div></aside>"""
            inner = sidebar(k, opt) + main + rp
            frame = f'<div class="frame">{inner}</div>'
        elif layout == "enterprise":
            frame = f'<div class="frame"><div class="topbar"><span class="brand">◆ DocWise AI</span><span>Workspace</span><span class="sp">Session isolated · no login (demo)</span></div><div class="body">{sidebar(k, opt)}{main}</div></div>'
        else:
            frame = f'<div class="frame">{sidebar(k, opt)}{main}</div>'
        states += f'<section class="state" id="s-{k}">{frame}</section>'
    js = """
<script>
function show(){var h=(location.hash||'#empty').slice(1);document.querySelectorAll('.state').forEach(function(s){s.classList.toggle('on',s.id==='s-'+h)});
document.querySelectorAll('.statebar a').forEach(function(a){a.classList.toggle('on',a.dataset.s===h)});}
window.addEventListener('hashchange',show);show();
</script>"""
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>DocWise AI — {title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS_COMMON}{css}</style></head><body>
<div class="statebar"><b>{title}</b>{tabs}<span class="mock-note">Mockup · illustrative sample content, not real results</span></div>
{states}{js}</body></html>"""


if __name__ == "__main__":
    for opt in THEMES:
        p = OUT / f"option_{opt}.html"
        p.write_text(page(opt), encoding="utf-8")
        print("wrote", p)
