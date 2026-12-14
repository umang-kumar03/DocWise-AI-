from nbhelper import NB, SETUP_CODE

LOAD_RES = '''import pandas as pd, json
res = PROJECT_ROOT / "experiments" / "results"
def show(name, **kw):
    f = res / name
    if f.exists():
        display(pd.read_csv(f, **kw).round(3)); return True
    print("NOT RUN / missing:", name); return False'''


def nb00(out):
    nb = NB("00 · Master Overview — DocWise AI",
            "Ye notebook poore project ka map hai: problem kya hai, architecture kaisa hai, kaunse notebook mein kya seekhenge, "
            "aur AI ke basic terms (training vs fine-tuning vs embedding vs indexing vs retrieval vs inference vs benchmarking).")
    nb.md("""## Project in one line
**DocWise AI** ek general-purpose *Multimodal Document Intelligence* system hai: koi bhi PDF upload karo (financial report, research paper,
notes, policy, manual…) aur uske upar grounded Q&A, summaries, multi-PDF comparison, table extraction, chart analysis aur safe calculations
— har jawab ke saath page-level citation. Agar evidence nahi mila to system honestly refuse karta hai.

## Notebook roadmap
| # | Notebook | Kya seekhenge |
|---|---|---|
| 00 | Master overview | Architecture, terms, roadmap |
| 01 | Data collection | Benchmarks (FinQA, QASPER, ChartQA, TAT-QA) + 21 real PDFs + eval questions |
| 02 | PDF processing | Text, tables, images, charts, OCR, cleaning |
| 03 | Chunking | Fixed vs recursive, token limits |
| 04 | Embeddings | MiniLM vs BGE |
| 05 | Retrieval | BM25, FAISS, Hybrid, RRF |
| 06 | Reranking | Cross-encoder with/without |
| 07 | Multimodal | Chart / table understanding via Gemini (vision) |
| 08 | Numerical reasoning | Safe calculator, FinQA programs |
| 09 | Benchmark evaluation | All metrics + final config |
| 10 | Unseen PDF testing | New real PDFs, end-to-end |
| 11 | Final application | Engine, FastAPI, Streamlit, tests |

## Architecture (Section 7 of spec)
```
PDF upload → validate (type/size/encryption/pages, SHA-256 dedupe)
 → parse (PyMuPDF text blocks + font sizes, tables, images/drawings, OCR fallback)
 → clean (headers/footers, hyphenation, page labels)
 → chunk (structure-aware recursive; tables row-groups with header; visual descriptions)
 → embed (MiniLM / BGE) → FAISS IndexFlatIP  +  BM25
 → query: (follow-up rewrite) → dense top-30 + BM25 top-30 → RRF (k=60) → cross-encoder rerank top-20 → final 6
 → evidence-sufficiency gate (calibrated reranker threshold)
 → [calculation? → LLM extracts operands → safe calculator verifies operands in evidence]
 → [visual page? → page image to Gemini]
 → Gemini Flash answer with [S#] citations → citation verification → Answer + evidence panel
```
""")
    nb.step("Step 0 · Setup", "Project path set kar rahe hain aur (Colab mein) dependencies install.",
            "Har notebook standalone chalna chahiye — Colab ya local.", "Colab detect → zip unzip → pip install; local → parent folder.",
            "Kuch nahi (Colab mein project zip upload karna hoga).", "`PROJECT_ROOT` path.", "Baaki sab cells isi path par depend karte hain.",
            SETUP_CODE)
    nb.step("Step 1 · Look at the configuration",
            "`config/settings.yaml` aur `config/model_config.yaml` padh rahe hain.",
            "Saare hyper-parameters (chunk size, top-k, threshold, model ids) code mein hardcode nahi — config mein hain.",
            "`docwise.config.get_settings()` YAML load karta hai + `DOCWISE_*` env overrides.",
            "YAML files.", "Settings dict.", "Experiments ke baad final values yahin likhi jaati hain.",
            '''from docwise.config import get_settings
s = get_settings()
for sec in ("chunking", "retrieval", "answering"):
    print(sec, "=>", s[sec])
print("LLM:", s["llm"]["provider"], s["llm"]["model_id"])''')
    nb.md("""## Core terms (interview mein zaroor poochte hain)
| Term | Matlab | Is project mein |
|---|---|---|
| **Training** | Random/initial weights se model ko data par optimise karna (gradient descent) | ❌ Nahi kiya |
| **Fine-tuning** | Pretrained model ke weights ko naye task ke data par aur update karna | ❌ Nahi kiya |
| **Embedding generation** | Pretrained model se text → vector (sirf forward pass = inference) | ✅ MiniLM / BGE |
| **Indexing** | Vectors/tokens ko search-friendly structure mein rakhna | ✅ FAISS + BM25 |
| **Retrieval** | Query ke liye relevant chunks dhoondhna | ✅ Hybrid + RRF |
| **Reranking** | Candidates ko zyada accurate model se re-score | ✅ Cross-encoder |
| **Inference** | Trained model se output lena | ✅ Embeddings, reranker, Gemini |
| **Benchmarking** | Fixed dataset par metrics measure karna | ✅ QASPER, FinQA, TAT-QA (+ ChartQA pending) |

**Kyun training nahi?** RAG mein knowledge documents se aati hai, weights se nahi. Naya PDF = naya index, retraining nahi.
Isliye system kisi bhi domain ke PDF par kaam karta hai (general-purpose), aur hum sirf configuration choices (chunking, model, fusion,
threshold) ko validation data par *select/calibrate* karte hain — ye bhi training nahi hai.""")
    nb.step("Step 2 · Experiment status at a glance",
            "Kaunse experiments RUN hue aur kaunse NOT RUN (with exact command) — ye file padh rahe hain.",
            "Honesty rule: koi result fabricate nahi; jo nahi chala wo clearly marked.",
            "`experiments/results/experiment_status.json` benchmark scripts aur final report ne likha.",
            "JSON file.", "Status table.", "Results ka trust level samajhne ke liye.",
            '''import json, pandas as pd
f = PROJECT_ROOT / "experiments" / "results" / "experiment_status.json"
if f.exists():
    st = json.loads(f.read_text())
    display(pd.DataFrame(st["experiments"])[["id", "status", "dataset", "sample", "command"]])
else:
    print("experiment_status.json not generated yet")''')
    nb.interview([("RAG kya hai, aur fine-tuning se kab behtar?", "Retrieval-Augmented Generation: pehle relevant evidence dhoondo, phir LLM ko sirf us evidence se answer karne do. Jab knowledge user ke documents mein ho aur badalti rahe, RAG behtar: koi retraining nahi, citations milte hain, hallucination kam."),
                  ("Is project ka sabse important design decision?", "Evidence-first: hybrid retrieval + reranker + sufficiency gate + citation verification + safe calculator. LLM sirf evidence ke saath likhta hai, khud se numbers calculate nahi karta.")])
    nb.save(out)


def nb01(out):
    nb = NB("01 · Data Collection — Benchmarks, Real-World PDFs, Evaluation Questions",
            "Teen tarah ka data: (1) public benchmarks (FinQA, QASPER, ChartQA, TAT-QA), (2) 21 real-world PDFs, (3) custom evaluation questions. "
            "Har ek ka schema, split, license aur sample size honestly document karenge.")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Where datasets live",
            "Dataset root folder check kar rahe hain (`~/.docwise/datasets`, env `DOCWISE_DATASETS_DIR`).",
            "Datasets bade hain aur ZIP mein redistribute nahi karte — script se download hote hain.",
            "`scripts/download_datasets.py` official sources (GitHub / Hugging Face) se laata hai.",
            "Env var / default path.", "Kaunsa dataset present hai.", "Benchmarks (notebook 09) ka input.",
            '''import os
from pathlib import Path
DS = Path(os.environ.get("DOCWISE_DATASETS_DIR", Path.home() / ".docwise" / "datasets"))
for name in ("finqa", "tatqa", "qasper", "chartqa"):
    p = DS / name
    print(f"{name:8s}", "present" if p.exists() else "missing  -> python scripts/download_datasets.py --only " + name)''')
    nb.step("Step 2 · FinQA — schema and one example",
            "FinQA ka ek example dekh rahe hain: pre_text, table, post_text, question, program, answer, gold_inds.",
            "Financial numerical reasoning ka standard benchmark; `gold_inds` batata hai kaunse sentences/rows evidence hain → retrieval eval possible.",
            "Project loader `load_finqa()` har example ko facts list + gold fact ids mein convert karta hai (table rows 'row | header: value' text).",
            "`dev.json` (official split).", "Ek `FactExample`.", "Retrieval + calculator validation.",
            '''from docwise.evaluation.datasets import load_finqa
if (DS / "finqa").exists():
    ex = load_finqa(DS, "dev", n=1)[0]
    print("Q:", ex.question); print("program:", ex.program, "| answer:", ex.answer)
    print(len(ex.units), "candidate units; gold:", [u[:100] for u, i in zip(ex.units, ex.unit_ids) if i in ex.gold])''')
    nb.step("Step 3 · TAT-QA — hybrid table + text QA",
            "TAT-QA example: table + paragraphs + question + answer_type + derivation.",
            "Table+text dono par reasoning (arithmetic, span, count) — DocWise ke table understanding ke liye relevant.",
            "`load_tatqa()`; gold evidence = `rel_paragraphs` + table (jab answer_from table ho).",
            "`tatqa_dataset_dev.json`.", "Ek example.", "Retrieval + arithmetic validation.",
            '''from docwise.evaluation.datasets import load_tatqa
if (DS / "tatqa").exists():
    ex = load_tatqa(DS, "dev", n=1)[0]
    print("Q:", ex.question); print("answer:", ex.answer, "| meta:", ex.meta, "| derivation:", ex.program)''')
    nb.step("Step 4 · QASPER — research-paper QA with evidence",
            "QASPER paper ke questions, evidence paragraphs, aur unanswerable flags dekh rahe hain.",
            "Research papers par long-document retrieval + *unanswerable questions* — hamare hallucination gate ko calibrate karne ke liye perfect.",
            "`load_qasper()` har paper ko pseudo `ParsedDocument` banata hai (sections → headings) taaki wahi chunker chale.",
            "HF `allenai/qasper` parquet (dev/test splits).", "Paper + questions.", "Chunking, retrieval, answerability experiments.",
            '''from docwise.evaluation.datasets import load_qasper
if (DS / "qasper").exists():
    paper = load_qasper(DS, "dev", n_papers=1)[0]
    print(paper.title); q = next((q for q in paper.questions if q.evidence), paper.questions[0])
    print("Q:", q.question, "| answerable:", q.answerable); print("evidence:", [e[:100] for e in q.evidence][:2])''')
    nb.step("Step 5 · ChartQA — honest status",
            "ChartQA ka status check kar rahe hain.",
            "ChartQA chart images par QA hai → isko evaluate karne ke liye vision LLM (Gemini) call chahiye.",
            "Bina `GEMINI_API_KEY` ke experiment NOT RUN mark hota hai, exact command ke saath.",
            "Meta file.", "Status.", "Multimodal claim ka evidence (pending).",
            '''import json
f = PROJECT_ROOT / "experiments/results/chartqa_test__meta.json"
print(json.dumps(json.loads(f.read_text()), indent=1) if f.exists() else "chartqa meta missing")''')
    nb.step("Step 6 · Real-world PDF manifest (21 documents)",
            "21 public PDFs ka manifest: domain, source URL, license, pages, checksum, dev/test split.",
            "Benchmarks clean hote hain; real PDFs messy — dono par evaluate karna zaroori.",
            "`scripts/download_documents.py` manifest padhkar download + SHA-256 + page count verify karta hai. Restricted-license docs ZIP mein nahi (sirf URL).",
            "`data/manifests/real_world_pdfs.csv`.", "Table + counts.", "Notebook 10 aur real-world eval.",
            '''import pandas as pd
m = pd.read_csv(PROJECT_ROOT / "data/manifests/real_world_pdfs.csv")
display(m[["doc_id", "domain", "name", "publisher", "split", "license", "redistributable"]])
print(m.groupby(["domain", "split"]).size().unstack(fill_value=0))''')
    nb.step("Step 7 · Download status (what actually downloaded)",
            "Download status file padh rahe hain — pages, checksum, status.",
            "Claim sirf wahi jo verify hua: 'downloaded' tabhi jab file + checksum present.",
            "Script status CSV likhta hai.", "Status CSV.", "Table.", "Honesty / reproducibility.",
            '''f = PROJECT_ROOT / "data/manifests/real_world_pdfs_status.csv"
display(pd.read_csv(f)) if f.exists() else print("Run: python scripts/download_documents.py")''')
    nb.step("Step 8 · Custom evaluation questions",
            "Real PDFs ke liye banaye 79 questions dekh rahe hain (answerable + unanswerable + multi-doc).",
            "Real-world performance measure karne ke liye labelled questions chahiye.",
            "Questions LLM-assisted (Claude) draft hue; har expected answer ka 'anchor' text PDF mein search karke page verify kiya. **Human-verified nahi** — ye clearly disclosed hai.",
            "`data/evaluation_questions/realworld_questions.jsonl`.", "Counts by split/category.", "Real-world eval (notebook 09/10).",
            '''q = pd.read_json(PROJECT_ROOT / "data/evaluation_questions/realworld_questions.jsonl", lines=True)
print(len(q), "questions"); display(q.groupby(["split", "answerable"]).size().unstack(fill_value=0))
display(q[["question_id", "doc_id", "question_category", "question", "supporting_pages"]].head(8))''')
    nb.interview([("Dev/test split kyun?", "Configuration (chunking, threshold) dev par choose karte hain; final numbers held-out test par report — warna optimistic bias (overfitting to eval)."),
                  ("Synthetic data kahan use kiya?", "Sirf unit tests ke liye (tests/fixtures), clearly labelled. Evaluation real benchmarks + real PDFs par.")])
    nb.save(out)


def nb07(out):
    nb = NB("07 · Multimodal — Graph, Chart & Table Understanding",
            "Text extraction se charts samajh nahi aate (bars/lines drawings hote hain). Isliye visual pages ko image banakar multimodal LLM (Gemini) ko bhejte hain. "
            "Tables ko PyMuPDF se structured extract karte hain.")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Find visual pages in a real PDF",
            "World Bank report mein chart-heavy pages detect kar rahe hain.",
            "Har page Gemini ko bhejna mehenga/slow hai; sirf visual pages bhejte hain.",
            "Heuristic: vector drawings count + image area fraction ≥ thresholds (`settings.yaml → ingestion`).",
            "PDF.", "Visual page numbers.", "Multimodal pipeline ka filter.",
            '''from docwise.ingestion.pdf_parser import PDFParser, render_page_png
PDF = PROJECT_ROOT / "data/sample_documents/biz_01.pdf"
doc = PDFParser(ocr_enabled=False).parse(PDF)
vis = [p.page for p in doc.pages if p.is_visual]
print(len(vis), "visual pages:", vis[:15])''')
    nb.step("Step 2 · Render a chart page to an image",
            "Ek visual page ko PNG render karke dikha rahe hain.",
            "Vision LLM ko image input chahiye.",
            "`page.get_pixmap(dpi=110)` → PNG bytes.", "Page number.", "Image.", "Gemini ka input.",
            '''from IPython.display import Image, display
png = render_page_png(PDF, vis[0], dpi=80); display(Image(png, width=600))''')
    nb.step("Step 3 · The visual-analysis prompt (no fabrication rules)",
            "Prompt padh rahe hain jo Gemini ko chart describe karne ke liye bhejte hain.",
            "Charts se values padhna error-prone hai; prompt 'exact' (label printed) vs 'approximate' (axis se estimate) alag karwata hai aur guessing mana karta hai.",
            "JSON output schema: chart_type, title, axes, series, values[{label, value, exact}], key_observations.",
            "—", "Prompt text.", "Chart answers ka quality control.",
            '''from docwise.generation.prompts import VISUAL_ANALYSIS
print(VISUAL_ANALYSIS[:1500])''')
    nb.step("Step 4 · Live Gemini chart analysis (only if key present)",
            "Agar `GEMINI_API_KEY` set hai to chart page ko Gemini se analyse karte hain; warna honestly skip.",
            "Mock LLM image nahi padh sakta — mock output ko chart understanding claim karna galat hoga.",
            "`get_llm_or_fallback()` key check karta hai; `generate(images=[png], json_mode=True)`.",
            "PNG + prompt.", "JSON description ya skip message.", "Analyse Graph feature.",
            '''from docwise.generation.llm import get_llm_or_fallback
from docwise.multimodal.visual import describe_visual_json
llm, warn = get_llm_or_fallback()
if llm.is_live:
    r = llm.generate(VISUAL_ANALYSIS, images=[png], json_mode=True)
    print(describe_visual_json(r.json()))
else:
    print("SKIPPED (NOT RUN): no GEMINI_API_KEY. Set it and re-run this cell.", warn)''')
    nb.step("Step 5 · Table understanding (no LLM needed)",
            "Report ke tables ko DataFrame mein convert kar rahe hain.",
            "Tables numeric questions ka main source; structured extraction se calculator ko exact values milti hain.",
            "PyMuPDF `find_tables()` → cells → header detect → `TableData.to_dataframe()`; numbers `parse_number` se (commas, brackets = negative, %).",
            "Parsed doc.", "DataFrames.", "Extract Table feature + numeric reasoning.",
            '''tabs = [t for p in doc.pages for t in p.tables]
print(len(tabs), "tables")
if tabs:
    t = max(tabs, key=lambda t: len(t.rows)); print("page", t.page); display(t.to_dataframe().head(10))''')
    nb.step("Step 6 · Multimodal ablation status",
            "Multimodal ablation (chart questions with vs without page images) ka status.",
            "Ye claim karne ke liye ki vision madad karta hai, measured comparison chahiye.",
            "Live LLM ke bina NOT RUN; exact command `experiment_status.json` mein.", "Status file.", "Row.", "Honest reporting.",
            '''import json
f = PROJECT_ROOT / "experiments/results/experiment_status.json"
if f.exists():
    for e in json.loads(f.read_text())["experiments"]:
        if "multimodal" in e["id"] or "chartqa" in e["id"]: print(e["id"], "|", e["status"], "|", e.get("command"))''')
    nb.interview([("Chart se value kaise nikalte ho bina hallucination?", "Vision LLM ko strict JSON schema dete hain jisme har value 'exact' (printed label) ya 'approximate' (axis estimate) mark hoti hai; answer mein approximate values ko 'approximately' bolte hain; agar readable nahi to refuse."),
                  ("Kya documents external API par jaate hain?", "Haan — live mode mein relevant chunks aur visual page images Gemini ko jaate hain. App UI aur README mein ye disclose hai.")])
    nb.save(out)


def nb08(out):
    nb = NB("08 · Numerical Reasoning — Safe Calculator",
            "LLMs arithmetic mein galti karte hain. Isliye DocWise mein LLM sirf *operands aur operation* choose karta hai; calculation predefined Python functions karte hain, "
            "aur har operand evidence mein verify hota hai. Koi `eval`/`exec` nahi.")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Raw percentage change by hand",
            "Spec ka example: revenue 100 crore → 240 crore.",
            "Formula pehle samajhna, phir module.",
            "% change = (new − old) / old × 100 = (240 − 100)/100 × 100 = 140%.",
            "100, 240.", "140.0", "Calculator ka base.",
            'old, new = 100, 240\nprint((new - old) / old * 100)')
    nb.step("Step 2 · Same with the project calculator (formula + verification)",
            "`calculate()` se result + formula + calculation string + operand verification.",
            "User ko transparent derivation dikhana; aur ensure karna ki numbers document se aaye.",
            "Operand.value evidence text mein dhoondha jaata hai (unit scaling ke saath: crore/million/%).",
            "Operands + evidence dict.", "`CalculationResult`.", "Answers ka 'Calculation' block.",
            '''from docwise.reasoning.numeric import calculate, Operand, OPERATIONS
ev = {"S1": "Revenue was 100 crore in FY2023 and rose to 240 crore in FY2024."}
r = calculate("percentage_change", [Operand("FY2023 revenue", 100, "crore", "S1"), Operand("FY2024 revenue", 240, "crore", "S1")], evidence=ev)
print(r.calculation, "| verified:", r.verified_operands)
print("available operations:", list(OPERATIONS))''')
    nb.step("Step 3 · Unverified operand is flagged",
            "Aisa operand de rahe hain jo evidence mein nahi hai.",
            "Hallucinated number ko pakadna zaroori.",
            "Verification fail → `verified_operands=False` + warning; engine aise result ko answer mein use nahi karta.",
            "Fake operand.", "Warning.", "Hallucination control.",
            '''r = calculate("percentage_change", [Operand("a", 100, "crore", "S1"), Operand("b", 310, "crore", "S1")], evidence=ev)
print(r.verified_operands, r.warnings)''')
    nb.step("Step 4 · CAGR, margin, statistics",
            "Doosre operations try kar rahe hain.", "Financial/analytics questions mein common.",
            "CAGR = (end/start)^(1/years) − 1.", "Numbers.", "Results with formulas.", "Calculator coverage.",
            '''for op, xs, kw in [("cagr", [Operand("2019", 50), Operand("2024", 80), Operand("years", 5)], {}),
                  ("profit_margin", [Operand("profit", 12), Operand("revenue", 80)], {}),
                  ("average", [Operand("q1", 10), Operand("q2", 14), Operand("q3", 9)], {})]:
    print(op, "->", calculate(op, xs).calculation)''')
    nb.step("Step 5 · Why no eval(): AST-restricted arithmetic",
            "`safe_arithmetic` sirf numbers aur + − × ÷ ** allow karta hai.",
            "Document content untrusted hai; `eval` se code injection possible.",
            "Python `ast` parse → sirf whitelisted node types evaluate; baaki par error.",
            "Expressions.", "Value ya error.", "Security.",
            '''from docwise.reasoning.numeric import safe_arithmetic
print(safe_arithmetic("(240-100)/100*100"))
try:
    safe_arithmetic("__import__('os').system('ls')")
except Exception as e:
    print("blocked:", type(e).__name__, e)''')
    nb.step("Step 6 · Validate the calculator on FinQA / TAT-QA gold programs",
            "Saved validation results: gold programs ko hamare executor se chala kar answer match rate.",
            "Calculator khud sahi hai ya nahi — ye isolate karke test (LLM ke bina).",
            "`execute_finqa_program` FinQA DSL (add/subtract/divide/table_max…) ko safe functions par map karta hai; tolerance 1e-2 relative (rounding).",
            "Result CSVs.", "Accuracy table.", "Numeric reliability ka evidence.",
            LOAD_RES + '''
show("calculator_validation__summary.csv")''',
            extra="**Note:** ye *calculator* ki accuracy hai jab operands gold hain. End-to-end numeric QA (LLM operand selection ke saath) ke liye live Gemini chahiye — NOT RUN.")
    nb.interview([("LLM ko calculation kyun nahi karne dete?", "Token-by-token generation arithmetic ke liye unreliable hai. Deterministic functions + operand verification se result reproducible aur auditable."),
                  ("Units ka kya (crore vs million)?", "parse_quantity scale words detect karta hai; agar operands ke units alag hain to warning + rescale.")])
    nb.save(out)


def nb09(out):
    nb = NB("09 · Benchmark Evaluation & Final Configuration",
            "Saare saved experiment results ek jagah: metrics ka math, dataset-wise comparison, real-world PDFs, aur final configuration kyun choose hua.")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Metrics implemented from scratch",
            "Toy example par P@K, R@K, Hit@K, MRR, nDCG compute kar rahe hain.",
            "Metric ka matlab samjhe bina result interpret nahi kar sakte.",
            "MRR = 1/rank(first relevant). nDCG@k = DCG/IDCG, DCG = Σ rel_i / log2(i+1).",
            "Ranking + relevant set.", "Metric values.", "Saare experiments isi module se.",
            '''from docwise.evaluation import metrics as M
# rels = relevance of each ranked chunk (1 = contains gold evidence); here ranks 2 and 4 are relevant
rels = [0, 1, 0, 1]
print("P@2", M.precision_at_k(rels, 2), "Hit@1", M.hit_at_k(rels, 1), "MRR", M.mrr(rels), "nDCG@4", round(M.ndcg_at_k(rels, 4), 3))
# Recall@k: fraction of gold evidence items covered by the top-k chunks (each chunk covers a set of gold ids)
print("R@2", M.recall_at_k([set(), {"g1"}, set(), {"g2"}], n_gold=2, k=2))
print("EM", M.exact_match("140%", "140 %"), "F1", round(M.token_f1("revenue grew 140%", "140% growth"), 2))''')
    nb.step("Step 2 · Retrieval results per dataset",
            "QASPER, FinQA, TAT-QA retrieval summaries.", "Method comparison across domains.",
            "Har CSV: method × metrics, sample size meta JSON mein.", "Result files.", "Tables.", "Final retrieval choice.",
            LOAD_RES + '''
for name in ["qasper_retrieval_dev", "qasper_retrieval_test", "finqa_retrieval_dev", "finqa_retrieval_test", "tatqa_retrieval_dev", "tatqa_retrieval_test"]:
    print("\\n==", name)
    if show(name + "__summary.csv"):
        m = res / (name + "__meta.json")
        if m.exists(): print({k: v for k, v in json.loads(m.read_text()).items() if k in ("n_queries", "n_papers", "n_examples", "seed", "date")})''')
    nb.step("Step 3 · Unanswerable detection (QASPER)",
            "Sufficiency gate ki performance: unanswerable questions ko refuse karna vs answerable ko answer karna.",
            "Hallucination control ka measurable part.",
            "Threshold dev par calibrate (max balanced accuracy), test par report.",
            "Answerability CSV/JSON.", "Precision/recall/threshold.", "`answering.sufficiency_threshold`.",
            LOAD_RES + '''
for f in ["sufficiency_threshold.json"]:
    p = res / f; print(p.read_text() if p.exists() else "missing " + f)
import pandas as pd
for sp in ("dev", "test"):
    f = res / f"qasper_answerability_{sp}.csv"
    if f.exists():
        d = pd.read_csv(f); print(sp, "n =", len(d)); display(d.groupby("answerable").top_rerank_score.describe().round(2))''')
    nb.step("Step 4 · Real-world PDF results",
            "21 real PDFs par retrieval (doc-scoped aur all-docs) + answerability.",
            "Benchmark se real usage tak generalisation check.",
            "`scripts/run_realworld_eval.py`; page-level hit (expected page retrieved?).",
            "Result files.", "Tables.", "Generalisation evidence.",
            LOAD_RES + '''
show("realworld_retrieval_dev__summary.csv"); show("realworld_retrieval_test__summary.csv")''')
    nb.step("Step 5 · Plots",
            "Saved comparison plots dikha rahe hain.", "Visual comparison.", "`scripts/make_plots.py` se generate.",
            "PNG files.", "Charts.", "README/interview ke liye.",
            '''from IPython.display import Image, display
for p in sorted((PROJECT_ROOT / "experiments/plots").glob("*.png")):
    print(p.name); display(Image(str(p), width=700))''')
    nb.step("Step 6 · Final configuration + reasoning",
            "`final_configuration.json` padh rahe hain.", "Kyun ye config — evidence ke saath.",
            "Selection rule: dev results par best quality, latency tie-breaker; test sirf reporting.",
            "JSON.", "Config + justification.", "settings.yaml isi se match karta hai.",
            '''f = res / "final_configuration.json"
print(json.dumps(json.loads(f.read_text()), indent=2) if f.exists() else "not generated")''')
    nb.step("Step 7 · What was NOT run",
            "NOT RUN experiments aur unke commands.", "Honesty.", "Status file.", "JSON.", "List.", "Pending work for Codex/live key.",
            '''f = res / "experiment_status.json"
if f.exists():
    for e in json.loads(f.read_text())["experiments"]:
        if e["status"] != "RUN": print(f"- {e['id']}: {e['status']}\\n    {e.get('command')}\\n    reason: {e.get('reason', '')}")''')
    nb.interview([("MRR aur Recall@5 mein kya fark?", "Recall@5: kya relevant item top-5 mein hai (coverage). MRR: pehla relevant kitna upar (ranking quality)."),
                  ("Faithfulness kaise measure karte?", "Answer ke har claim ko cited evidence se check karna (LLM judge ya NLI). Humara judge script ready hai par live LLM ke bina NOT RUN — isliye koi faithfulness number claim nahi.")])
    nb.save(out)


def nb10(out):
    nb = NB("10 · Unseen PDF Testing — End-to-End on Held-out Real Documents",
            "Held-out (test split) real PDFs par poora pipeline chalate hain: upload → process → questions → answers + citations. "
            "Bina API key ke offline extractive mode chalta hai (clearly labelled).")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Create an isolated workspace",
            "Naya session workspace bana rahe hain (temporary folder).", "Har user/session ke documents alag rehne chahiye.",
            "`Workspace(session_id, root, persist=False)`.", "Temp dir.", "Workspace object.", "Session isolation.",
            '''import tempfile
from docwise.storage.workspace import Workspace
from docwise.pipeline.service import DocWiseService
ws = Workspace(root=tempfile.mkdtemp(), persist=False)
svc = DocWiseService(ws)
print("LLM:", svc.llm.name, svc.llm.model, "| live:", svc.llm.is_live, "|", svc.llm_warning or "")''')
    nb.step("Step 2 · Upload held-out PDFs",
            "Test-split PDFs (jo config choose karte waqt use nahi hue) upload kar rahe hain.",
            "Unseen documents par generalisation dikhana.",
            "`svc.upload(bytes, filename)` → validate → parse → chunk → embed → index; timings record.",
            "PDF bytes.", "Doc records + stats.", "Real app flow.",
            '''import pandas as pd, time
m = pd.read_csv(PROJECT_ROOT / "data/manifests/real_world_pdfs.csv")
test_docs = m[(m.split == "test")]
folder = PROJECT_ROOT / "data/sample_documents"
recs = []
for _, r in test_docs.iterrows():
    p = folder / f"{r.doc_id}.pdf"
    if not p.exists(): print("not bundled (download with scripts/download_documents.py):", r.doc_id); continue
    t = time.perf_counter(); rec = svc.upload(p.read_bytes(), p.name)
    recs.append({**{k: rec.get(k) for k in ("filename", "n_pages", "n_chunks", "n_tables", "n_visual_pages", "status")}, "seconds": round(time.perf_counter() - t, 1)})
pd.DataFrame(recs)''')
    nb.step("Step 3 · Ask the held-out evaluation questions",
            "Test-split questions poochh rahe hain aur status/citations dekh rahe hain.",
            "End-to-end behaviour: answer, citation page, refusal on unanswerable.",
            "`svc.ask()`; citation page vs expected pages compare.", "Questions JSONL.", "Results table.", "Real-world QA evidence.",
            '''q = pd.read_json(PROJECT_ROOT / "data/evaluation_questions/realworld_questions.jsonl", lines=True)
name2id = {d["filename"]: d["doc_id"] for d in svc.documents()}
rows = []
for _, x in q[(q.split == "test")].iterrows():
    ids = [name2id.get(f"{d}.pdf") for d in x.doc_id.split(",")]
    if None in ids: continue
    out = svc.ask(x.question, ids)
    pages = sorted({p for c in out["citations"] for p in range(c["page_start"], c["page_end"] + 1)})
    rows.append({"qid": x.question_id, "answerable": x.answerable, "status": out["status"], "cited_pages": pages,
                 "expected": x.supporting_pages, "page_hit": bool(set(pages) & set(x.supporting_pages or []))})
df = pd.DataFrame(rows); display(df)
print(df.groupby("answerable")[["page_hit"]].mean(), "\\nrefusal rate:", df.groupby("answerable").status.apply(lambda s: (s == "insufficient_evidence").mean()))''',
            extra="**Note:** offline mode mein 'answer' text extractive hota hai (top evidence sentences); ye LLM answer quality ka measure NAHI hai. Citation/page aur refusal behaviour retrieval + gate ko test karta hai.")
    nb.step("Step 4 · Summaries and comparison on unseen docs",
            "Ek summary aur ek multi-doc comparison chala rahe hain.", "Baaki features bhi unseen PDFs par chalne chahiye.",
            "`svc.summarize`, `svc.chat(action='compare')`.", "Doc ids.", "Outputs.", "Feature coverage.",
            '''ids = list(name2id.values())
s = svc.summarize(ids[:1], kind="short"); print(s["status"], s["answer"][:600])
c = svc.chat("Compare the main topics of these documents", ids[:2], action="compare"); print(c["status"], c["answer"][:600])''')
    nb.step("Step 5 · Cleanup", "Workspace delete.", "Privacy: session data persist nahi karna.", "`ws.destroy()`.", "—", "—", "Session lifecycle.",
            'ws.destroy(); print("workspace removed")')
    nb.interview([("Unseen PDF par system kaise kaam karta hai bina retraining?", "Har naya PDF sirf parse + chunk + embed + index hota hai; models pretrained aur frozen hain."),
                  ("Kaise pata ki answer sahi page se aaya?", "Har answer ke citations [S#] verify hote hain ki wo retrieved evidence ke IDs hain aur text-supported hain; eval mein cited page vs expected page compare.")])
    nb.save(out)


def nb11(out):
    nb = NB("11 · Final Application — Engine, FastAPI, Streamlit, Tests",
            "Final config ke saath application layer: same core engine teen tarah se use hota hai — Python, FastAPI, Streamlit. Deployment is notebook ka scope nahi.")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Core service with a sample PDF",
            "Service bana kar ek PDF upload aur chat router use kar rahe hain.",
            "UI aur API dono yahi service call karte hain — ek hi logic.",
            "`DocWiseService.chat()` message ko route karta hai: qa / summarize / compare / graph / tables.",
            "PDF.", "Answer dict.", "Application core.",
            '''import tempfile
from docwise.storage.workspace import Workspace
from docwise.pipeline.service import DocWiseService
svc = DocWiseService(Workspace(root=tempfile.mkdtemp(), persist=False))
rec = svc.upload((PROJECT_ROOT / "data/sample_documents/gen_01.pdf").read_bytes(), "gen_01.pdf")
for msg in ["What is Form W-4 used for?", "Summarize this document", "Extract the tables"]:
    out = svc.chat(msg); print(f"[{out['task']}] {out['status']}:", out["answer"][:200].replace("\\n", " "), [c["page_start"] for c in out["citations"]][:5])''')
    nb.step("Step 2 · Hallucination control in action",
            "Document se bahar ka sawal poochh rahe hain.", "Refusal behaviour verify karna.",
            "Reranker max score < calibrated threshold → exact insufficiency message, koi LLM call nahi.",
            "Out-of-scope question.", "Refusal.", "Trust.",
            '''out = svc.chat("Who won the 2018 FIFA World Cup?")
print(out["status"], "|", out["answer"])''')
    nb.step("Step 3 · FastAPI via TestClient",
            "Backend endpoints in-process test kar rahe hain (server start kiye bina).",
            "API contract verify: health, upload, ask.",
            "`fastapi.testclient.TestClient(app)`; har request `X-Workspace-Id` header se isolated workspace.",
            "PDF bytes.", "JSON responses.", "Backend layer.",
            '''import uuid, sys
sys.path.insert(0, str(PROJECT_ROOT))          # backend/ package lives at the project root
from fastapi.testclient import TestClient
from backend.main import app
c = TestClient(app); H = {"X-Workspace-Id": uuid.uuid4().hex}
print(c.get("/api/v1/health").json())
import time
r = c.post("/api/v1/documents", headers=H, files=[("files", ("gen_01.pdf", (PROJECT_ROOT / "data/sample_documents/gen_01.pdf").read_bytes(), "application/pdf"))])
doc = r.json()[0]; print(r.status_code, doc["doc_id"], doc["status"])
for _ in range(60):   # background processing -> poll status
    st = c.get(f"/api/v1/documents/{doc['doc_id']}", headers=H).json()["status"]
    if st in ("indexed", "failed"): break
    time.sleep(1)
print("status:", st)
print(c.post("/api/v1/ask", headers=H, json={"question": "What is Form W-4 used for?"}).json()["status"])''')
    nb.step("Step 4 · Run the test suite",
            "Pytest suite (unit + integration + 12 end-to-end workflows) chala rahe hain.",
            "'Tested' claim sirf executed tests par.",
            "Mocked LLM tests offline chalte hain; live Gemini tests key ke bina skip.",
            "tests/ folder.", "Pass/fail/skip counts.", "Quality gate.",
            '''import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider"], cwd=PROJECT_ROOT, capture_output=True, text=True)
print(r.stdout[-2500:])''')
    nb.step("Step 5 · How to launch the apps",
            "Commands print kar rahe hain (notebook se server chalana optional).",
            "Local run instructions.", "Streamlit local mode default; `DOCWISE_API_URL` set karo to FastAPI mode.",
            "—", "Commands.", "Run guide.",
            '''print("""Streamlit (local service mode):   streamlit run app.py
FastAPI backend:                   uvicorn backend.main:app --port 8000
Streamlit -> FastAPI mode:         DOCWISE_API_URL=http://localhost:8000 streamlit run app.py
Colab: use the notebook cells above; for the UI run streamlit with a tunnel of your choice (not covered).""")''')
    nb.interview([("Streamlit aur FastAPI dono kyun?", "Streamlit fast demo UI; FastAPI dusre clients ke liye REST contract. Dono same `DocWiseService` use karte hain → logic duplicate nahi."),
                  ("Kya ye production-ready hai?", "Nahi claim karte. Local/demo grade: session isolation, validation, timeouts hain; auth, rate limiting, horizontal scaling, security audit nahi hue.")])
    nb.save(out)
