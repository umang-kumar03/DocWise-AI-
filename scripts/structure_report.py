"""Summarize saved outputs without querying documents or providers."""

import json
from pathlib import Path

import pandas as pd

root = Path("experiments/structure")
questions = list(map(json.loads, (root / "freeze.jsonl").read_text().splitlines()))


def summarize(g):
    pos = g[g.positive]
    neg = g[~g.positive]
    answers = pos[~pos.refused]
    num = pos[pos.kind == "numerical"]
    return dict(
        n=len(g),
        positive=len(pos),
        negative=len(neg),
        matches=int(pos.match.sum()),
        reference_rate=pos.match.mean(),
        page_hits=int(answers.cited.sum()),
        page_rate=answers.cited.mean(),
        r5=pos["rank"].between(1, 5).mean(),
        mrr=(1 / pos["rank"].replace(0, float("inf"))).mean(),
        numerical=num.match.mean(),
        cells=int(pos.cells.sum()),
        requested=int(pos.total.sum()),
        cell_rate=pos.cells.sum() / pos.total.sum() if pos.total.sum() else None,
        full_tables=pos[pos.kind == "table"].match.mean(),
        false_refusals=int(pos.refused.sum()),
        false_refusal_rate=pos.refused.mean(),
        correct_refusal_rate=neg.refused.mean(),
        unsupported_on_negatives=int((neg.status == "answered").sum()),
        errors=int((g.status == "error").sum()),
        median_ms=g.ms.median(),
        p95_ms=g.ms.quantile(0.95),
        api_requests=0,
    )


results = []
for rev in ["before", "after"]:
    rows = [json.loads(l) for i in range(5) for l in (root / f"{rev}{i}.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == list(range(len(questions)))
    for r, q in zip(rows, questions):
        assert (r["doc"], r["kind"]) == (q["doc"], q["kind"])
        r["positive"] = q["page"] > 0
    df = pd.DataFrame(rows)
    fresh = df[(df.split == "test") & ~df.doc.isin(["1512.03385", "fw9"])]
    for split, group in [
        *df.groupby("split"),
        ("without_prior", fresh),
        ("public_only_without_prior", fresh[fresh.domain != "synthetic"]),
    ]:
        for key in ["split", "domain", "kind", "doc"]:
            for value, g in group.groupby(key):
                results.append(dict(revision=rev, split=split, group=key, value=value, **summarize(g)))
summary = pd.DataFrame(results).round(5)
summary.to_csv(root / "metrics.csv", index=False)
print(summary.query("split=='test' and group=='split'").to_string(index=False))
print(
    summary.query("split=='test' and group=='kind'")[
        ["revision", "value", "n", "matches", "false_refusals", "cells", "requested"]
    ].to_string(index=False)
)
