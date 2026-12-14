"""Replay archived scores. Select on development only, before reading test."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments/results"


def read(split):
    with (ROOT / f"qasper_answerability_{split}.csv").open() as f:
        return [(float(row["top_rerank_score"]), row["answerable"] == "True") for row in csv.DictReader(f)]


def score(rows, threshold):
    pos = sum(y for _, y in rows)
    return dict(threshold=threshold, answerable=pos, unanswerable=len(rows)-pos,
                false_refusals=sum(s < threshold and y for s, y in rows),
                correct_refusals=sum(s < threshold and not y for s, y in rows))


if __name__ == "__main__":
    dev = read("dev")
    # Conservative alternative: maximise specificity subject to 80% sensitivity.
    options = [score(dev, i / 100) for i in range(-1500, 1501)]
    chosen = max((x for x in options if x["false_refusals"] <= .2*x["answerable"]),
                 key=lambda x: (x["correct_refusals"], -x["false_refusals"]))
    results = {k: [score(rows, t) for t in (-5.43, chosen["threshold"])]
               for k, rows in (("dev", dev), ("test", read("test")))}
    (ROOT / "gate_replay.json").write_text(json.dumps(results, indent=2)+"\n")
    print(results)
