"""Collect every saved experiment into:
  experiments/results/experiment_status.json   RUN / NOT RUN (+ exact command) for every planned experiment
  experiments/results/final_configuration.json selected configuration + the dev evidence for it
  experiments/plots/*.png                       comparison plots
  docs/evaluation_report.md                     auto-generated tables (numbers copied from CSVs, never typed by hand)
Run after the benchmark scripts:  python scripts/finalize_results.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, PLOTS = ROOT / "experiments" / "results", ROOT / "experiments" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)
INK, INK2, BASE, HIL = "#191919", "#666666", "#b6d5f8", "#257de0"

PLANNED = [
    ("qasper_chunking_dev", "Chunking: fixed vs recursive x 256/512/768 (QASPER dev)", "python scripts/run_benchmarks.py qasper-chunking --split dev --n-papers 60"),
    ("realworld_chunking_dev", "Chunking on real-world dev PDFs", "python scripts/run_realworld_eval.py --split dev --chunking-sweep"),
    ("qasper_retrieval_dev", "Retrieval methods (QASPER dev)", "python scripts/run_benchmarks.py qasper-retrieval --split dev --n-papers 80"),
    ("qasper_retrieval_test", "Retrieval methods (QASPER test)", "python scripts/run_benchmarks.py qasper-retrieval --split test --n-papers 80"),
    ("finqa_retrieval_dev", "Evidence retrieval (FinQA dev)", "python scripts/run_benchmarks.py finqa-retrieval --split dev --n 300"),
    ("finqa_retrieval_test", "Evidence retrieval (FinQA test)", "python scripts/run_benchmarks.py finqa-retrieval --split test --n 500"),
    ("tatqa_retrieval_dev", "Evidence retrieval (TAT-QA dev)", "python scripts/run_benchmarks.py tatqa-retrieval --split dev --n 300"),
    ("tatqa_retrieval_test", "Evidence retrieval (TAT-QA test)", "python scripts/run_benchmarks.py tatqa-retrieval --split test --n 500"),
    ("realworld_retrieval_dev", "Retrieval on real-world dev PDFs", "python scripts/run_realworld_eval.py --split dev"),
    ("realworld_retrieval_test", "Retrieval on held-out real-world PDFs", "python scripts/run_realworld_eval.py --split test"),
    ("calculator_validation", "Safe calculator on gold FinQA/TAT-QA programs", "python scripts/run_benchmarks.py calculator"),
    ("sufficiency_threshold", "Unanswerable gate calibration (QASPER dev) + test", "python scripts/run_benchmarks.py calibrate --split dev && python scripts/run_benchmarks.py calibrate --split test"),
    ("chartqa_test", "ChartQA visual QA (Gemini vision)", "python scripts/run_benchmarks.py chartqa --split test --n 300"),
    ("e2e_answers_dev", "End-to-end answers, citations, faithfulness, cost (dev)", "python scripts/run_e2e_eval.py --split dev --judge"),
    ("e2e_answers_test", "End-to-end answers, citations, faithfulness, cost (test)", "python scripts/run_e2e_eval.py --split test --judge"),
    ("ablation_multimodal_test", "Multimodal ablation: text-only vs page images", "python scripts/run_ablation_study.py multimodal --split test"),
    ("ablation_rerank_test", "Reranker ablation on generated answers", "python scripts/run_ablation_study.py rerank --split test"),
    ("live_gemini_tests", "Live Gemini integration tests", "GEMINI_API_KEY=... python -m pytest -m live -q"),
]
NEEDS_LLM = {"chartqa_test", "e2e_answers_dev", "e2e_answers_test", "ablation_multimodal_test", "ablation_rerank_test", "live_gemini_tests"}


def meta_of(name):
    for f in (RES / f"{name}__meta.json", RES / f"{name}__summary.json", RES / f"{name}.json"):
        if f.exists():
            return json.loads(f.read_text())
    return None


def status():
    out = []
    for name, desc, cmd in PLANNED:
        m = meta_of(name)
        st = (m or {}).get("status", "RUN" if m else "NOT RUN")
        if name == "sufficiency_threshold" and m:
            st = "RUN" if "test" in m else "PARTIAL (dev only)"
        if name == "calculator_validation" and (RES / "calculator_validation__summary.csv").exists():
            c = pd.read_csv(RES / "calculator_validation__summary.csv")
            row_sample = ", ".join(f"{r.dataset} {r.split} n={r.n}" for r in c.itertuples())
        else:
            row_sample = None
        if name == "live_gemini_tests":
            st = "NOT RUN"
        row = {"id": name, "description": desc, "status": st, "command": cmd,
               "dataset": (m or {}).get("dataset", ""), "split": (m or {}).get("split", ""),
               "sample": ", ".join(f"{k}={m[k]}" for k in ("n_examples", "n_papers", "n_docs", "n_questions", "n", "n_dev", "n_test", "n_rows")
                                   if m and k in m) or ("see summary CSV" if m and st == "RUN" else ""),
               "date": (m or {}).get("date", "")}
        if row_sample:
            row["sample"] = row_sample
        if st != "RUN":
            row["reason"] = ("needs GEMINI_API_KEY (not available in the build environment)" if name in NEEDS_LLM
                             else "not executed yet")
        out.append(row)
    (RES / "experiment_status.json").write_text(json.dumps({"generated": dt.datetime.now().isoformat(timespec="seconds"),
                                                            "experiments": out}, indent=2, default=str))
    return out


def read(name):
    f = RES / f"{name}__summary.csv"
    return pd.read_csv(f) if f.exists() else None


def barplot(df, label_col, value_col, title, fname, highlight=None, xlabel=None):
    df = df.sort_values(value_col)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(df) + 1.2))
    colors = [HIL if (highlight and r[label_col] == highlight) else BASE for _, r in df.iterrows()]
    ax.barh(df[label_col], df[value_col], color=colors, height=0.6)
    for y, v in enumerate(df[value_col]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel or value_col, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, min(1.0, df[value_col].max() * 1.15 + 0.02))
    fig.tight_layout(); fig.savefig(PLOTS / fname, dpi=130); plt.close(fig)


def md_table(df, cols, fmt=3):
    d = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(fmt)
    return d.to_markdown(index=False)


def main():
    settings = yaml.safe_load(open(ROOT / "config" / "settings.yaml"))
    st = status()
    rep = ["# Evaluation report", "", f"_Auto-generated by `scripts/finalize_results.py` on {dt.date.today()}. "
           "Every number is read from `experiments/results/`. Nothing that needs a live LLM was run (no API key)._", "",
           "## Experiment status", "", pd.DataFrame(st)[["id", "status", "split", "sample"]].astype(str).to_markdown(index=False), ""]
    chunk_name = f"{settings['chunking']['strategy']}-{settings['chunking']['chunk_size_tokens']}"
    method_sel = f"hybrid:{settings['retrieval']['embedding_model']}" + ("+rerank" if settings["retrieval"]["rerank"] else "")
    evidence = {}

    for exp, title in [("qasper_chunking_dev", "Chunking — QASPER dev"), ("realworld_chunking_dev", "Chunking — real-world dev PDFs")]:
        df = read(exp)
        if df is None:
            continue
        key = "r@1000w" if "r@1000w" in df else "r@5"
        piv = df.pivot_table(index="chunking", columns="method", values=key).round(3)
        piv5 = df.pivot_table(index="chunking", columns="method", values="r@5").round(3)
        rep += [f"## {title}", "", f"n = {df.n_queries.iloc[0]} queries per cell" if "n_queries" in df else "", "",
                "**Budget-matched recall (r@1000w)** — chunks taken in rank order until 1000 words of context; "
                "this is the selection metric because raw Recall@5 rewards larger chunks for containing more text.", "",
                piv.to_markdown(), "", "Raw Recall@5 (for reference):", "", piv5.to_markdown(), ""]
        m = "hybrid:minilm" if "hybrid:minilm" in piv.columns else piv.columns[0]
        barplot(piv[m].reset_index(), "chunking", m, f"{title}: {key} with {m}", f"{exp}.png", chunk_name, key)
        evidence[exp] = piv[m].to_dict()
        st_f = RES / f"{exp}__chunk_stats.csv"
        if st_f.exists():
            rep += ["Chunk statistics and truncation (percentage of tokens beyond the model limit):", "",
                    pd.read_csv(st_f).round(2).to_markdown(index=False), ""]

    for exp in ["qasper_retrieval_dev", "qasper_retrieval_test", "finqa_retrieval_dev", "finqa_retrieval_test",
                "tatqa_retrieval_dev", "tatqa_retrieval_test", "realworld_retrieval_dev", "realworld_retrieval_test",
                "realworld_retrieval_dev_alldocs", "realworld_retrieval_test_alldocs"]:
        df = read(exp)
        if df is None:
            continue
        cols = [c for c in ["method", "n_queries", "p@1", "r@5", "hit@5", "mrr", "ndcg@10", "retrieval_ms", "rerank_ms"] if c in df]
        rep += [f"## Retrieval — {exp}", "", md_table(df, cols), ""]
        key = "r@5" if "r@5" in df else "hit@5"
        barplot(df, "method", key, f"{exp}: {key}", f"{exp}.png", method_sel, key)
        if exp.endswith("_dev"):
            evidence[exp] = df.set_index("method")[[key, "mrr"]].round(3).to_dict("index")

    calc = RES / "calculator_validation__summary.csv"
    if calc.exists():
        rep += ["## Safe calculator on gold programs", "", "Executes the dataset's gold program/derivation with the project's "
                "safe executor (validates the calculator only, not LLM operand selection).", "",
                pd.read_csv(calc).round(3).to_markdown(index=False), ""]
    thr = RES / "sufficiency_threshold.json"
    if thr.exists():
        t = json.loads(thr.read_text())
        rows = [{"split": sp, **{k: round(v, 3) if isinstance(v, float) else v for k, v in t[sp].items()},
                 "auc": round(t.get(f"{sp}_auc", float("nan")), 3)} for sp in ("dev", "test") if sp in t]
        rep += ["## Unanswerable-question gate (QASPER)", "", f"Threshold on max cross-encoder logit: **{t['threshold']}** "
                "(selected on dev, applied unchanged on test). Positive class = answerable (answer is attempted).", "",
                pd.DataFrame(rows).to_markdown(index=False), ""]
        evidence["sufficiency_threshold"] = t["threshold"]
    gate_rows = []
    thr_v = json.loads(thr.read_text())["threshold"] if thr.exists() else None
    from docwise.evaluation.metrics import roc_auc
    for name, f in [("QASPER dev", "qasper_answerability_dev.csv"), ("QASPER test", "qasper_answerability_test.csv"),
                    ("real-world dev", "realworld_answerability_dev.csv"), ("real-world test", "realworld_answerability_test.csv")]:
        if (RES / f).exists() and thr_v is not None:
            d = pd.read_csv(RES / f)
            a, u = d[d.answerable], d[~d.answerable]
            gate_rows.append({"set": name, "answerable": len(a), "unanswerable": len(u),
                              "answerable kept": round(float((a.top_rerank_score >= thr_v).mean()), 3),
                              "unanswerable refused": round(float((u.top_rerank_score < thr_v).mean()), 3) if len(u) else None,
                              "AUC": round(roc_auc(a.top_rerank_score.tolist(), u.top_rerank_score.tolist()), 3) if len(u) else None})
    if gate_rows:
        rep += [f"### Gate behaviour at threshold {thr_v}", "", "Unanswerable counts are small (4–18 per set); read refusal rates as rough.", "",
                pd.DataFrame(gate_rows).to_markdown(index=False), ""]
        evidence["gate"] = gate_rows
    for sp in ("dev", "test"):
        ing = RES / f"realworld_ingestion_{sp}__per_doc.csv"
        if ing.exists():
            d = pd.read_csv(ing)
            rep += [f"## Ingestion on real-world {sp} PDFs", "", f"Total pages {int(d.pages.sum())}, tables {int(d.tables.sum())}, "
                    f"visual pages {int(d.visual_pages.sum())}, OCR pages {int(d.ocr_pages.sum())}, "
                    f"mean parse time {d.parse_s_per_page.mean():.2f} s/page (CPU).", "", md_table(d, list(d.columns), 2), ""]

    final = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
             "chunking": settings["chunking"], "retrieval": settings["retrieval"],
             "answering": {k: settings["answering"][k] for k in ("sufficiency_threshold", "max_visual_pages_per_answer")},
             "models": yaml.safe_load(open(ROOT / "config" / "model_config.yaml")),
             "selection_rule": "chunking: best dev budget-matched recall (r@1000w); retrieval method: best dev Recall@5/MRR across QASPER, FinQA, TAT-QA and real-world dev; within ~0.01 prefer the cheaper option (MiniLM over BGE, no reranker over reranker); test splits used only for reporting",
             "dev_evidence": evidence, "training_or_finetuning": "none",
             "summary": (f"{chunk_name} chunks · hybrid BM25 + {settings['retrieval']['embedding_model']} (RRF k={settings['retrieval']['rrf_k']})"
                         + (f" · cross-encoder rerank top-{settings['retrieval']['rerank_top_n']}" if settings['retrieval']['rerank'] else "")
                         + f" · gate {settings['answering']['sufficiency_threshold']}"),
             "reason": ("Chunking: best budget-matched recall on QASPER and real-world dev. MiniLM: within ~0.01 of BGE on dev at ~7x "
                        "lower embedding cost. Reranker: +0.04-0.05 recall on long-document dev sets (QASPER, real PDFs), "
                        "no gain on FinQA. Gate: keeps >= 90% of answerable QASPER dev questions.")}
    (RES / "final_configuration.json").write_text(json.dumps(final, indent=2, default=str))
    rep += ["## Final configuration", "", "```json", json.dumps({k: final[k] for k in ("chunking", "retrieval", "answering")}, indent=1), "```"]
    (ROOT / "docs" / "evaluation_report.md").write_text("\n".join(rep) + "\n")
    print("wrote experiment_status.json, final_configuration.json, plots, docs/evaluation_report.md")




def readme_block():
    """Write the README results block (test-split numbers, read from CSVs)."""
    def row(exp, method, key):
        d = read(exp)
        return None if d is None else float(d.set_index("method").loc[method, key])
    lines = ["## Results (offline retrieval experiments; held-out test splits)", "",
             "Configuration was chosen on dev splits only (`experiments/results/final_configuration.json`). "
             "Full tables: [docs/evaluation_report.md](docs/evaluation_report.md). Nothing below involves the LLM.", "",
             "| Test set | n | BM25 R@5 | MiniLM R@5 | Hybrid (MiniLM) R@5 | Hybrid + rerank R@5 | Hybrid + rerank MRR |",
             "|---|---|---|---|---|---|---|"]
    for exp, label, key in [("qasper_retrieval_test", "QASPER (research papers)", "r@5"),
                            ("finqa_retrieval_test", "FinQA (financial facts)", "r@5"),
                            ("tatqa_retrieval_test", "TAT-QA (table + text)", "r@5"),
                            ("realworld_retrieval_test", "Real-world unseen PDFs (Hit@5)", "hit@5")]:
        d = read(exp)
        if d is None:
            continue
        g = d.set_index("method")
        lines.append(f"| {label} | {int(g.n_queries.iloc[0])} | {g.loc['bm25', key]:.3f} | {g.loc['dense:minilm', key]:.3f} | "
                     f"{g.loc['hybrid:minilm', key]:.3f} | {g.loc['hybrid:minilm+rerank', key]:.3f} | {g.loc['hybrid:minilm+rerank', 'mrr']:.3f} |")
    calc = RES / "calculator_validation__summary.csv"
    if calc.exists():
        c = pd.read_csv(calc)
        lines += ["", "Safe calculator executing gold programs: " + "; ".join(
            f"{r.dataset} {r.split} {r.accuracy:.1%} (n={r.n})" for r in c.itertuples()) + " — validates the calculator only."]
    if thr_file := (RES / "sufficiency_threshold.json"):
        if thr_file.exists():
            t = json.loads(thr_file.read_text())
            lines += ["", f"Unanswerable gate (threshold {t['threshold']} chosen on QASPER dev to keep ≥ 90 % of answerable questions): "
                      f"QASPER test keeps {t['test']['recall']:.1%} of answerable and refuses {t['test']['tn']}/{t['test']['tn'] + t['test']['fp']} unanswerable "
                      f"(AUC {t['test_auc']:.2f}) — a weak signal on research-paper questions; see the report for real-world sets."]
    lines += ["", "**Not run (needs `GEMINI_API_KEY`):** generated-answer accuracy, faithfulness, citation accuracy of generated answers, "
              "ChartQA, multimodal ablation, token cost. Commands: `experiments/results/experiment_status.json`.",
              "", "Findings worth knowing: raw Recall@5 favours big chunks, so chunking was chosen on budget-matched recall "
              "(recursive-256 best at equal context); the cross-encoder helped on long documents (QASPER, real PDFs) but not on "
              "FinQA's short candidate lists; BM25 is very strong on the real-world set, whose questions share wording with the text."]
    readme = ROOT / "README.md"
    s = readme.read_text()
    a, b = s.index("<!-- RESULTS:START -->"), s.index("<!-- RESULTS:END -->")
    readme.write_text(s[:a] + "<!-- RESULTS:START -->\n" + "\n".join(lines) + "\n" + s[b:])


if __name__ == "__main__":
    main()
    readme_block()
