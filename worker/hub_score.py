"""Apply the project evaluators to a validated Hub run, preserving raw outputs."""

import json
from pathlib import Path
import sys

from worker.evaluators.hallusionbench import HB_PROTOCOL, hallusion_bundle_metrics, score_hallusionbench_rows
from worker.evaluators.pope import POPE_PROTOCOL, pope_bundle_metrics, score_pope_rows


def score_bundle(bundle, protocol):
    samples = bundle["samples"]
    rows = [{
        **sample["metadata"],
        "sample_id": sample["sample_id"],
        "question": sample["question"],
        "reference": sample["reference"],
        "status": sample["status"],
        "response": sample["response"],
    } for sample in samples]
    if protocol == "pope":
        invalid = []
        normalized = []
        for row in rows:
            prediction = (row["response"] or "").strip().lower().removesuffix(".").strip()
            if row["status"] == "completed" and prediction not in {"yes", "no"}:
                invalid.append(row)
            else:
                normalized.append({**row, "prediction": prediction})
        scored, summary = score_pope_rows(normalized)
        summary["by_strategy"] = {key: data for key, data in summary["by_strategy"].items() if data["n"]}
        metrics = pope_bundle_metrics(summary) if summary["overall"]["n"] else []
        metrics.append({"key": "invalid", "label": "Đầu ra không đúng Yes/No", "value": len(invalid), "unit": "count"})
        for row in invalid:
            scored.append({"sample_id": row["sample_id"], "evaluation": {"protocol": POPE_PROTOCOL, "result": {
                "strategy": row["strategy"], "reference": row["reference"], "prediction": None,
                "is_correct": None, "error_type": "format_violation",
            }}})
        tag, evaluated = POPE_PROTOCOL, summary["overall"]["n"]
    elif protocol == "hallusionbench":
        scored, summary = score_hallusionbench_rows([{**row, "model_answer": row["response"]} for row in rows])
        metrics = hallusion_bundle_metrics(summary)
        counts = summary["summary_counts"]
        unavailable = set()
        for metric, denominator in (("aAcc", "scored_questions"), ("fAcc", "scored_figures"), ("qAcc", "scored_complete_pairs")):
            if not counts[denominator]:
                unavailable.add(metric)
        metrics = [metric for metric in metrics if metric["key"] not in unavailable]
        tag, evaluated = HB_PROTOCOL, counts["scored_questions"]
    else:
        raise ValueError(f"Unsupported Hub scoring protocol: {protocol}")
    by_id = {sample["sample_id"]: sample["evaluation"] for sample in scored}
    return {
        **bundle,
        "benchmark": {"protocol": tag, "evaluated_samples": evaluated, "metrics": metrics},
        "samples": [{**sample, "evaluation": by_id.get(sample["sample_id"])} for sample in samples],
    }


if __name__ == "__main__":
    source, target, protocol = sys.argv[1:]
    bundle = json.loads(Path(source).read_bytes())
    Path(target).write_text(json.dumps(score_bundle(bundle, protocol), ensure_ascii=False), encoding="utf-8")
