"""Run DocWise AI benchmark experiments and write machine-readable results.

Every run writes
  experiments/results/<name>__per_query.csv   one row per (query, method)
  experiments/results/<name>__summary.csv     macro-averaged metrics per method/config
  experiments/results/<name>__meta.json       dataset, split, sample size, seed, models, versions, date, status

Experiments (all CPU, no LLM needed unless stated):
  qasper-chunking   fixed vs recursive chunking x {256,512,768} on QASPER (dev)
  qasper-retrieval  BM25 / MiniLM / BGE / hybrid / +rerank on QASPER + answerability scores
  finqa-retrieval   same methods on FinQA supporting-fact retrieval (text sentences + table rows)
  tatqa-retrieval   same methods on TAT-QA (paragraphs + table)
  calculator        execute FinQA gold programs / TAT-QA arithmetic derivations with the safe calculator
  chartqa           Gemini chart QA (requires GEMINI_API_KEY; otherwise recorded as NOT RUN)

Examples
  python scripts/run_benchmarks.py qasper-chunking --split dev --n-papers 80
  python scripts/run_benchmarks.py qasper-retrieval --split dev --n-papers 80 --chunking recursive-256
  python scripts/run_benchmarks.py finqa-retrieval --split test --n 400
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from docwise.chunking.chunkers import ChunkingConfig, get_token_counter, make_chunker, truncation_report  # noqa: E402
from docwise.embeddings.encoder import get_embedder  # noqa: E402
from docwise.evaluation import datasets as D  # noqa: E402
from docwise.evaluation.metrics import binary_report, numeric_match, roc_auc  # noqa: E402
from docwise.evaluation.retrieval_bench import Query, run_corpus  # noqa: E402
from docwise.reasoning.numeric import CalculationError, execute_finqa_program, safe_arithmetic  # noqa: E402
from docwise.reranking.cross_encoder import get_reranker  # noqa: E402

RES = ROOT / "experiments" / "results"
RES.mkdir(parents=True, exist_ok=True)
ALL_METHODS = ["bm25", "dense:minilm", "dense:bge", "hybrid:minilm", "hybrid:bge",
               "hybrid:minilm+rerank", "hybrid:bge+rerank"]
METRIC_COLS = ["mrr", "p@1", "p@3", "p@5", "r@1", "r@3", "r@5", "r@10", "hit@1", "hit@3", "hit@5", "hit@10",
               "ndcg@5", "ndcg@10", "r@500w", "r@1000w", "r@1500w", "retrieval_ms", "rerank_ms", "top5_words"]


def versions() -> dict:
    import faiss, pymupdf, sentence_transformers, torch, transformers  # noqa: E401
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__, "faiss": faiss.__version__,
            "pymupdf": pymupdf.VersionBind, "platform": platform.platform(), "cpu_only": not torch.cuda.is_available()}


def save(name: str, rows: list[dict], meta: dict, group_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{name}__per_query.csv", index=False)
    cols = [c for c in METRIC_COLS if c in df.columns]
    summ = df.groupby(group_cols)[cols].mean().reset_index()
    summ.insert(len(group_cols), "n_queries", df.groupby(group_cols).size().values)
    summ.to_csv(RES / f"{name}__summary.csv", index=False)
    meta.update({"date": dt.datetime.now().isoformat(timespec="seconds"), "versions": versions(), "status": "RUN",
                 "n_rows": len(df)})
    (RES / f"{name}__meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return summ


def embedders_for(methods):
    keys = {m.split(":")[1].split("+")[0] for m in methods if ":" in m}
    return {k: get_embedder(k) for k in keys}


# ----------------------------------------------------------------------------- QASPER
def _qasper_queries(paper, require_evidence=True):
    qs = []
    for q in paper.questions:
        if require_evidence and not (q.answerable and q.evidence):
            continue
        qs.append((q, Query(qid=q.qid, text=q.question, n_gold=len(q.evidence),
                             meta={"paper": paper.paper_id, "answerable": q.answerable})))
    return qs


def qasper_chunking(args):
    papers = D.load_qasper(Path(args.data), args.split, args.n_papers, args.seed)
    methods = args.methods or ["bm25", "dense:minilm", "dense:bge", "hybrid:minilm", "hybrid:bge"]
    embs = embedders_for(methods)
    tc = get_token_counter("sentence-transformers/all-MiniLM-L6-v2")
    rows, trunc, build = [], [], []
    for strategy in ("fixed", "recursive"):
        for size in args.sizes:
            cfg = ChunkingConfig(strategy=strategy, chunk_size=size, overlap=max(size // 8, 16))
            t0 = time.perf_counter()
            all_chunks = []
            for p in papers:
                chunks = make_chunker(cfg, tc).chunk(p.doc)
                all_chunks += chunks
                qs = _qasper_queries(p)
                if not qs:
                    continue
                texts = [c.text for c in chunks]
                qmap = {qq.qid: q for q, qq in qs}
                r, timing = run_corpus(texts, [qq for _, qq in qs],
                                       lambda qq, i: {k for k, ev in enumerate(qmap[qq.qid].evidence) if D.covers(texts[i], ev)},
                                       methods, embs, None, eval_k=10)
                for x in r:
                    x.update(chunking=cfg.name, strategy=strategy, chunk_size=size)
                rows += r
                build.append({"chunking": cfg.name, **{f"embed_{k}_s": v for k, v in timing["embed_s"].items()},
                              "n_chunks": len(chunks)})
            tr = {"chunking": cfg.name, "n_chunks": len(all_chunks),
                  "mean_tokens": float(np.mean([c.n_tokens for c in all_chunks])),
                  **{f"minilm_{k}": v for k, v in truncation_report(all_chunks, 256).items() if k != "n_chunks"},
                  **{f"bge_{k}": v for k, v in truncation_report(all_chunks, 512).items() if k != "n_chunks"},
                  "wall_s": time.perf_counter() - t0}
            trunc.append(tr)
            print(tr)
    b = pd.DataFrame(build).groupby("chunking").sum(numeric_only=True).reset_index()
    tdf = pd.DataFrame(trunc).merge(b.drop(columns=["n_chunks"]), on="chunking")
    tdf.to_csv(RES / f"qasper_chunking_{args.split}__chunk_stats.csv", index=False)
    save(f"qasper_chunking_{args.split}", rows,
         {"experiment": "chunking", "dataset": "QASPER v0.3", "split": args.split, "n_papers": len(papers),
          "seed": args.seed, "methods": methods, "sizes": args.sizes,
          "relevance": "retrieved chunk covers a gold evidence paragraph if it contains >=60% of its content words",
          "query_filter": "questions where all annotators found it answerable and evidence is non-empty (first annotator's evidence)"},
         ["chunking", "method"])


def qasper_retrieval(args):
    papers = D.load_qasper(Path(args.data), args.split, args.n_papers, args.seed)
    methods = args.methods or ALL_METHODS
    embs = embedders_for(methods)
    reranker = get_reranker()
    strategy, size = args.chunking.split("-")
    cfg = ChunkingConfig(strategy=strategy, chunk_size=int(size), overlap=max(int(size) // 8, 16))
    tc = get_token_counter("sentence-transformers/all-MiniLM-L6-v2")
    rows, ans_rows = [], []
    for p in papers:
        chunks = make_chunker(cfg, tc).chunk(p.doc)
        texts = [c.text for c in chunks]
        qs = _qasper_queries(p)
        qmap = {qq.qid: q for q, qq in qs}
        if qs:
            r, _ = run_corpus(texts, [qq for _, qq in qs],
                              lambda qq, i: {k for k, ev in enumerate(qmap[qq.qid].evidence) if D.covers(texts[i], ev)},
                              methods, embs, reranker, eval_k=10)
            rows += r
        # answerability: top cross-encoder score for every question with a clear label
        clear = [q for q in p.questions if q.answerable is not None]
        if clear and args.answerability:
            qq = [Query(qid=q.qid, text=q.question, n_gold=0, meta={"paper": p.paper_id, "answerable": q.answerable})
                  for q in clear]
            r2, _ = run_corpus(texts, qq, lambda q, i: set(), [args.gate_method], embs, reranker, eval_k=10)
            ans_rows += [{"qid": x["qid"], "paper": x["paper"], "answerable": x["answerable"],
                          "top_rerank_score": x["top_rerank_score"]} for x in r2]
    name = f"qasper_retrieval_{args.split}"
    save(name, rows, {"experiment": "retrieval_methods", "dataset": "QASPER v0.3", "split": args.split,
                      "n_papers": len(papers), "seed": args.seed, "chunking": cfg.name, "methods": methods,
                      "rerank_top_n": 20, "k_candidates": 30, "rrf_k": 60}, ["method"])
    if ans_rows:
        pd.DataFrame(ans_rows).to_csv(RES / f"qasper_answerability_{args.split}.csv", index=False)
        calibrate_threshold(args.split)


def calibrate_threshold(split: str):
    """Choose the sufficiency threshold on DEV (max balanced accuracy), apply unchanged on TEST."""
    dev = RES / "qasper_answerability_dev.csv"
    out = RES / "sufficiency_threshold.json"
    if split == "dev" and dev.exists():
        df = pd.read_csv(dev)
        best = None
        for thr in np.arange(-11, 9, 0.25):
            rep = binary_report(df["answerable"].astype(int).tolist(), (df["top_rerank_score"] >= thr).astype(int).tolist())
            if best is None or rep["balanced_accuracy"] > best[1]["balanced_accuracy"]:
                best = (float(thr), rep)
        pos = df[df.answerable]["top_rerank_score"].tolist()
        neg = df[~df.answerable]["top_rerank_score"].tolist()
        # Operating point used in the app: keep >= 90% of answerable dev questions (false refusals are costly and the
        # LLM prompt is a second refusal line). The balanced-accuracy optimum is recorded for comparison.
        keep = 0.90
        thr90 = float(np.floor(np.quantile(pos, 1 - keep, method="lower") * 100) / 100)
        rep90 = binary_report(df["answerable"].astype(int).tolist(), (df["top_rerank_score"] >= thr90).astype(int).tolist())
        res = {"selected_on": "qasper dev", "rule": f"largest threshold keeping >= {keep:.0%} of answerable dev questions",
               "threshold": thr90, "dev": rep90, "balanced_accuracy_optimum": {"threshold": best[0], "dev": best[1]},
               "dev_auc": roc_auc(pos, neg), "n_dev": len(df), "n_dev_unanswerable": len(neg),
               "note": "Threshold on max cross-encoder logit. Retrieval-relevance gate, not a calibrated probability."}
        out.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
    elif split == "test" and out.exists():
        res = json.loads(out.read_text())
        df = pd.read_csv(RES / "qasper_answerability_test.csv")
        rep = binary_report(df["answerable"].astype(int).tolist(), (df["top_rerank_score"] >= res["threshold"]).astype(int).tolist())
        pos = df[df.answerable]["top_rerank_score"].tolist()
        neg = df[~df.answerable]["top_rerank_score"].tolist()
        res.update({"test": rep, "test_auc": roc_auc(pos, neg), "n_test": len(df), "n_test_unanswerable": len(neg)})
        out.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))


# ----------------------------------------------------------------------------- FinQA / TAT-QA
def fact_retrieval(args, loader, name):
    exs = loader(Path(args.data), args.split, args.n, args.seed)
    methods = args.methods or ALL_METHODS
    embs = embedders_for(methods)
    reranker = get_reranker()
    rows = []
    t0 = time.perf_counter()
    for e in exs:
        q = Query(qid=e.qid, text=e.question, n_gold=len(e.gold), meta={k: v for k, v in e.meta.items() if k != "answer_text"})
        ids = e.unit_ids
        r, _ = run_corpus(e.units, [q], lambda qq, i: ({ids[i]} if ids[i] in e.gold else set()), methods, embs, reranker,
                          k_candidates=30, eval_k=10)
        rows += r
    save(f"{name}_retrieval_{args.split}", rows,
         {"experiment": "retrieval_methods", "dataset": name, "split": args.split, "n_examples": len(exs),
          "seed": args.seed, "methods": methods, "corpus": "per-question candidate set (its own report's sentences/rows)",
          "wall_s": time.perf_counter() - t0}, ["method"])


def calculator(args):
    rows = []
    for split in ("dev", "test"):
        for e in D.load_finqa(Path(args.data), split):
            try:
                v = execute_finqa_program(e.program, e.table)
                ok = numeric_match(v, e.answer, rel_tol=1e-3) if e.answer not in ("yes", "no") else \
                    ((v == 1.0) == (e.answer == "yes"))
                rows.append({"dataset": "FinQA", "split": split, "qid": e.qid, "ok": ok, "error": ""})
            except (CalculationError, ValueError, IndexError, KeyError) as ex:
                rows.append({"dataset": "FinQA", "split": split, "qid": e.qid, "ok": False, "error": str(ex)[:120]})
        for e in D.load_tatqa(Path(args.data), split):
            if e.meta.get("answer_type") != "arithmetic" or not e.program:
                continue
            try:
                v = safe_arithmetic(e.program)
                ok = numeric_match(v, e.answer, rel_tol=5e-3)
                rows.append({"dataset": "TAT-QA", "split": split, "qid": e.qid, "ok": ok, "error": ""})
            except (CalculationError, ValueError) as ex:
                rows.append({"dataset": "TAT-QA", "split": split, "qid": e.qid, "ok": False, "error": str(ex)[:120]})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "calculator_validation__per_query.csv", index=False)
    summ = df.groupby(["dataset", "split"]).agg(n=("ok", "size"), accuracy=("ok", "mean"),
                                                 parse_errors=("error", lambda s: int((s != "").sum()))).reset_index()
    summ.to_csv(RES / "calculator_validation__summary.csv", index=False)
    (RES / "calculator_validation__meta.json").write_text(json.dumps({
        "experiment": "calculator_validation", "status": "RUN", "date": dt.datetime.now().isoformat(timespec="seconds"),
        "what": "Executes GOLD FinQA programs and GOLD TAT-QA arithmetic derivations with DocWise's predefined safe "
                "operations and compares with gold answers. Validates the calculator implementation only; it is NOT an "
                "end-to-end QA accuracy (operand extraction by the LLM is not involved).",
        "tolerance": {"FinQA": "rel 0.1%", "TAT-QA": "rel 0.5% (percent-aware)"}}, indent=2))
    print(summ.to_string(index=False))


def chartqa(args):
    from docwise.config import get_settings

    meta = {"experiment": "chartqa_visual_qa", "dataset": "ChartQA (HuggingFaceM4/ChartQA)", "split": args.split,
            "date": dt.datetime.now().isoformat(timespec="seconds")}
    if not get_settings().gemini_api_key:
        meta.update(status="NOT RUN", reason="GEMINI_API_KEY not available in the build environment",
                    command=f"GEMINI_API_KEY=... python scripts/run_benchmarks.py chartqa --split {args.split} --n {args.n}")
        (RES / f"chartqa_{args.split}__meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))
        return

    from docwise.evaluation.metrics import relaxed_accuracy
    from docwise.generation.llm import GeminiProvider

    llm = GeminiProvider()
    df = D.load_chartqa(Path(args.data), args.split, args.n, args.seed)
    rows = []
    for _, r in df.iterrows():
        img = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        prompt = (f"Answer the question about the chart with a single word or number only. If a value is not printed, "
                  f"estimate it from the chart.\nQuestion: {r['query']}")
        t = time.perf_counter()
        try:
            resp = llm.generate(prompt, images=[img], max_output_tokens=50)
            pred, err = resp.text.strip(), ""
        except Exception as e:  # noqa: BLE001
            pred, err, resp = "", str(e)[:120], None
        rows.append({"query": r["query"], "gold": r["label"], "pred": pred, "human": int(r["human_or_machine"] == 0),
                     "relaxed_acc": relaxed_accuracy(pred, str(r["label"])), "latency_ms": (time.perf_counter() - t) * 1000,
                     "in_tok": getattr(resp, "input_tokens", 0), "out_tok": getattr(resp, "output_tokens", 0), "error": err})
    out = pd.DataFrame(rows)
    out.to_csv(RES / f"chartqa_{args.split}__per_query.csv", index=False)
    meta.update(status="PARTIAL" if out.error.ne("").any() else "RUN", errors=int(out.error.ne("").sum()), n=len(out), model=llm.model, relaxed_accuracy=float(out.relaxed_acc.mean()),
                relaxed_accuracy_human=float(out[out.human == 1].relaxed_acc.mean()),
                relaxed_accuracy_augmented=float(out[out.human == 0].relaxed_acc.mean()), seed=args.seed)
    (RES / f"chartqa_{args.split}__meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["qasper-chunking", "qasper-retrieval", "finqa-retrieval", "tatqa-retrieval",
                                           "calculator", "chartqa", "calibrate"])
    ap.add_argument("--data", default=str(D.DEFAULT_ROOT))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-papers", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 768])
    ap.add_argument("--chunking", default="recursive-256")
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--answerability", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gate-method", default="hybrid:minilm+rerank")
    args = ap.parse_args()
    {"qasper-chunking": qasper_chunking, "qasper-retrieval": qasper_retrieval,
     "finqa-retrieval": lambda a: fact_retrieval(a, D.load_finqa, "finqa"),
     "tatqa-retrieval": lambda a: fact_retrieval(a, D.load_tatqa, "tatqa"),
     "calculator": calculator, "chartqa": chartqa, "calibrate": lambda a: calibrate_threshold(a.split)}[args.experiment](args)


if __name__ == "__main__":
    main()
