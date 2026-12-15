"""Report route, answer and format checks separately."""

import json
from pathlib import Path

import pandas as pd

root = Path("experiments/routing")
q = list(map(json.loads, (root / "questions.jsonl").read_text().splitlines()))


def metrics(g):
    answers = g[
        g.kind.isin(
            ["table", "quotation", "visual", "section", "summary", "factual", "multipart", "numerical", "comparison"]
        )
    ]
    negatives = g[g.kind.isin(["unanswerable", "ambiguous", "false_premise"])]
    responded = answers[answers.status == "answered"]

    def rate(name):
        return g[g.kind == name].match.mean()

    return dict(
        n=len(g),
        checks=int(g.match.sum()),
        answerable=len(answers),
        matches=int(answers.match.sum()),
        ref_rate=answers.match.mean(),
        answered=len(responded),
        page_hits=int(responded.cited.sum()),
        citation_page=responded.cited.mean(),
        recall5=answers["rank"].between(1, 5).mean(),
        complete_tables=rate("table"),
        cells=int(g.cells.sum()),
        requested=int(g.total.sum()),
        cell_rate=g.cells.sum() / g.total.sum() if g.total.sum() else None,
        summary_route=rate("summary_route"),
        metadata=rate("metadata"),
        visual_label=rate("visual"),
        inventory_coverage=rate("inventory"),
        false_refusal=(answers.status == "insufficient_evidence").mean(),
        negatives=len(negatives),
        correct_refusal=negatives.match.mean(),
        unsupported_negative_answers=int((negatives.status == "answered").sum()),
        errors=int((g.status == "error").sum()),
        median_ms=g.ms.median(),
        p95_ms=g.ms.quantile(0.95),
    )


out = []
for phase in ["before", "after"]:
    df = pd.DataFrame(
        [r for i in range(5) for r in map(json.loads, (root / f"{phase}{i}.jsonl").read_text().splitlines())]
    ).sort_values("id")
    assert list(df.id) == list(range(len(q))) and all(q[r.id]["kind"] == r.kind for r in df.itertuples())
    for split, g in df.groupby("split"):
        for col in ["split", "doc", "kind", "domain"]:
            for value, sub in g.groupby(col):
                out.append(dict(phase=phase, split=split, group=col, value=value, **metrics(sub)))
summary = pd.DataFrame(out).round(5)
summary.to_csv(root / "metrics.csv", index=False)
print(summary.query("split=='test' and group=='split'").to_string(index=False))
print(
    summary.query("split=='test' and group=='kind'")[
        ["phase", "value", "checks", "n", "unsupported_negative_answers"]
    ].to_string(index=False)
)
