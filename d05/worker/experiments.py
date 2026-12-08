"""Multi-experiment comparison utilities for D05."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import D05_SCHEMA_VERSION


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _fmt_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def compare_experiments(
    summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a side-by-side comparison table across multiple D05 evaluation summaries."""
    rows: list[dict[str, Any]] = []
    for summary in summaries:
        exp = summary["experiment"]
        counts = summary["overall"]["counts"]
        metrics = summary["overall"]["metrics"]
        rows.append(
            {
                "experiment_id": exp["experiment_id"],
                "notes": exp.get("notes", ""),
                "total_ground_truth": counts["total_ground_truth"],
                "evaluated_samples": counts["evaluated_samples"],
                "true_positive": counts["true_positive"],
                "false_negative": counts["false_negative"],
                "false_positive": counts["false_positive"],
                "true_negative": counts["true_negative"],
                "uncertain_total": counts["uncertain_total"],
                "technical_error": counts["technical_error"],
                "missing_prediction": counts["missing_prediction"],
                "precision": metrics["precision"],
                "recall_decided": metrics["recall_decided"],
                "recall_strict": metrics["recall_strict"],
                "f1_decided": metrics["f1_decided"],
                "f1_strict": metrics["f1_strict"],
                "false_alarm_rate": metrics["false_alarm_rate"],
                "uncertain_rate": metrics["uncertain_rate"],
                "accuracy_3class": metrics["accuracy_3class"],
            }
        )

    rows.sort(
        key=lambda r: (
            r["f1_strict"] if r["f1_strict"] is not None else -1.0,
            r["precision"] if r["precision"] is not None else -1.0,
        ),
        reverse=True,
    )

    return {
        "d05_schema_version": D05_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_experiments": len(rows),
        "experiments": rows,
    }


def write_comparison_artifacts(
    comparison: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Write JSON, CSV, and Markdown comparison reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = comparison["experiments"]

    json_path = output_dir / "experiment_comparison.json"
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_dir / "experiment_comparison.csv"
    fieldnames = [
        "experiment_id",
        "total_ground_truth",
        "evaluated_samples",
        "true_positive",
        "false_negative",
        "false_positive",
        "true_negative",
        "uncertain_total",
        "technical_error",
        "missing_prediction",
        "precision",
        "recall_decided",
        "recall_strict",
        "f1_decided",
        "f1_strict",
        "false_alarm_rate",
        "uncertain_rate",
        "accuracy_3class",
        "notes",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    lines = [
        "# Bảng so sánh thí nghiệm Detector (D05)",
        "",
        f"- **Thời điểm tạo:** `{comparison['generated_at']}`",
        f"- **Số thí nghiệm:** {comparison['total_experiments']}",
        "",
        "| Thí nghiệm | Mẫu đánh giá | Bắt đúng (TP) | Bỏ sót (FN) | Báo nhầm (FP) | Chưa rõ | Precision | Recall (strict) | F1 (strict) | Tỷ lệ báo nhầm | Tỷ lệ chưa rõ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['experiment_id']}` | {row['evaluated_samples']} | {row['true_positive']} | "
            f"{row['false_negative']} | {row['false_positive']} | {row['uncertain_total']} | "
            f"{_fmt_pct(row['precision'])} | {_fmt_pct(row['recall_strict'])} | "
            f"{_fmt_score(row['f1_strict'])} | {_fmt_pct(row['false_alarm_rate'])} | "
            f"{_fmt_pct(row['uncertain_rate'])} |"
        )
    lines.append("")

    md_path = output_dir / "experiment_comparison.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "comparison_json": json_path,
        "comparison_csv": csv_path,
        "comparison_md": md_path,
    }
