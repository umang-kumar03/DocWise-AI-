"""Report successful evaluations and errors separately, with paired-image accounting."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


def summarize(rows):
    valid = [row for row in rows if row["status"] != "error"]
    pos = [row for row in valid if row["answerable"]]
    neg = [row for row in valid if not row["answerable"]]
    answered = [row for row in pos if row["status"] == "answered"]
    grades = [row["judge"] for row in valid if row.get("judge") is not None]
    latency = [row["latency_ms"] for row in valid if row.get("latency_ms") is not None]
    return {
        "attempted": len(rows),
        "errors": len(rows) - len(valid),
        "answerable_completed": len(pos),
        "false_refusals": len(pos) - len(answered),
        "unanswerable_completed": len(neg),
        "correct_refusals": sum(row["status"] == "insufficient_evidence" for row in neg),
        "answered_positives": len(answered),
        "page_hits": sum(row["page_hit"] for row in answered),
        "token_f1_all_completed_positives": mean(row["f1"] for row in pos) if pos else None,
        "auto_judged": len(grades),
        "mean_judge_score": mean(grades) if grades else None,
        "median_latency_ms": median(latency) if latency else None,
        "with_page_images": sum(row["images"] > 0 for row in valid),
    }


def report(rows):
    adaptive = {r["question_id"]: r for r in rows if r["arm"] == "adaptive"}
    paired = [(adaptive[r["question_id"]], r) for r in rows if r["arm"] == "text" and r["question_id"] in adaptive]
    paired = [(a, b) for a, b in paired if a["images"] and "error" not in (a["status"], b["status"])]
    result = {prefix: summarize([r for q, r in adaptive.items() if q.startswith(prefix)]) for prefix in ("extra_", "rw_")}
    result["actual_image_pairs"] = {
        "n": len(paired),
        "image_f1": mean(a["f1"] for a, b in paired) if paired else None,
        "text_f1": mean(b["f1"] for a, b in paired) if paired else None,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(list(map(json.loads, args.file.read_text().splitlines()))), indent=2))
