"""Aggregate recorded rows only. Does not instantiate any models."""

from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "experiments/reliability"


def read(name):
    return pd.read_json(ROOT / (name + ".jsonl"), lines=True)


def summarize(d):
    pos = d[d.page > 0]
    neg = d[d.page == 0]
    substantive = pos[pos.status == "answered"]
    numerical = pos[pos.category.isin(["cell", "growth"])]
    relevant = (pos["rank"] > 0) & (pos["rank"] <= 5)
    return dict(
        n=len(d),
        positive=len(pos),
        negative=len(neg),
        hits=int(pos.hit.sum()),
        reference_match=pos.hit.mean(),
        r5=relevant.mean(),
        p5=relevant.mean() / 5,
        mrr=(1 / pos["rank"].where(pos["rank"] > 0)).fillna(0).mean(),
        answered=len(substantive),
        page_hits=int(substantive.cited.sum()),
        citation_page_rate=substantive.cited.mean(),
        numeric_n=len(numerical),
        numeric_match=numerical.hit.mean(),
        false_refusals=int((pos.status == "insufficient_evidence").sum()),
        false_refusal_rate=(pos.status == "insufficient_evidence").mean(),
        correct_refusal_rate=(neg.status == "insufficient_evidence").mean(),
        errors=int((d.status == "error").sum()),
        median_ms=d.ms.median(),
        p95_ms=d.ms.quantile(0.95),
    )


def main():
    probes = read("questions")
    assert probes.id.is_unique and not set(probes[probes.split == "dev"].sha256) & set(probes[probes.split == "test"].sha256)
    records = []
    for mode, prefix in [("bm25", ""), ("hybrid", "hybrid_")]:
        for split in ["dev", "test"]:
            for rev in ["before", "after"]:
                d = read(prefix + rev + "_" + split).merge(probes, on="id", validate="one_to_one")
                assert len(d) == (probes.split == split).sum() and (d.split == split).all()
                for key in ["all", "doc", "domain", "category"]:
                    for name, group in [("all", d)] if key == "all" else d.groupby(key):
                        records.append(dict(mode=mode, split=split, revision=rev, group=key, value=name, **summarize(group)))
    df = pd.DataFrame(records).round(5)
    df.to_csv(ROOT / "breakdown.csv", index=False)
    print(df[df.group == "all"].to_string(index=False))
    tasks = pd.concat([read("tasks_" + rev).assign(revision=rev) for rev in ["before", "after"]])
    tasks["answered"] = tasks.status == "answered"
    tasks.groupby(["revision", "split", "kind", "answerable"]).agg(
        n=("id", "size"),
        answered=("answered", "sum"),
        f1=("f1", "mean"),
        page_hit=("cited", "mean"),
        median_ms=("ms", "median"),
    ).round(4).to_csv(ROOT / "tasks_summary.csv")
    out = {}
    for phase in ["before", "after"]:
        rows = read("live/" + phase)
        out[phase] = dict(
            attempts=int(rows.attempts.sum()),
            input=sum(r.get("input_tokens", 0) for r in rows.usage),
            output=sum(r.get("output_tokens", 0) for r in rows.usage),
            median_ms=rows.ms.median(),
        )
    charts = read("live/chart")
    for image, rows in charts.groupby("image"):
        out["chart_image" if image else "chart_text"] = dict(
            n=len(rows),
            correct=int(rows.ok.sum()),
            input=int(rows.input.sum()),
            output=int(rows.output.sum()),
            median_ms=rows.ms.median(),
        )
    (ROOT / "live/usage.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
