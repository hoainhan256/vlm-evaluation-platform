"""Report and review-example exporters for D05."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .schema import GT_LABELS

CSV_COLUMNS = [
    "record_uid",
    "run_id",
    "sample_id",
    "dataset_name",
    "model_id",
    "category",
    "split",
    "gt_label",
    "pred_label",
    "pred_verdict",
    "outcome",
    "outcome_vi",
    "detector_id",
    "num_findings",
    "claims",
    "detector_evidence",
    "detector_status",
    "detector_error",
    "match_mode",
    "image_ref",
    "gt_reason",
    "gt_evidence",
]

EXAMPLE_GROUPS = [
    ("true_positive", "Bắt đúng lỗi tiền đề sai (True Positive)"),
    ("false_negative", "Bỏ sót lỗi tiền đề sai (False Negative)"),
    ("false_positive", "Báo nhầm trên câu trả lời đúng (False Positive)"),
    ("uncertain", "Kết luận chưa rõ (Uncertain / Thiếu bằng chứng)"),
    ("true_negative", "Đúng không báo nhầm (True Negative)"),
    ("technical_error", "Lỗi kỹ thuật detector (Technical Error)"),
]


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _fmt_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def _clean_text(text: str | None, max_len: int = 320) -> str:
    if not text:
        return "(trống)"
    cleaned = " ".join(str(text).split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1] + "…"
    return cleaned


def select_review_examples(
    per_sample_rows: list[dict[str, Any]],
    *,
    max_per_group: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Select diverse representative examples per outcome group across datasets."""
    buckets: dict[str, list[dict[str, Any]]] = {key: [] for key, _ in EXAMPLE_GROUPS}
    for row in per_sample_rows:
        outcome = row["outcome"]
        if outcome in buckets:
            buckets[outcome].append(row)
        elif outcome in {
            "uncertain_on_false_premise",
            "uncertain_on_correct",
            "unclear_matched",
        }:
            buckets["uncertain"].append(row)

    selected: dict[str, list[dict[str, Any]]] = {}
    for key, _ in EXAMPLE_GROUPS:
        candidates = buckets[key]
        # Prefer diversity across datasets first (round-robin by dataset_name)
        by_ds: dict[str, list[dict[str, Any]]] = {}
        for item in candidates:
            by_ds.setdefault(item["dataset_name"], []).append(item)
        picked: list[dict[str, Any]] = []
        ds_names = sorted(by_ds)
        idx = 0
        while len(picked) < max_per_group and ds_names:
            made_progress = False
            for ds in ds_names:
                ds_list = by_ds[ds]
                if idx < len(ds_list) and len(picked) < max_per_group:
                    picked.append(ds_list[idx])
                    made_progress = True
            if not made_progress:
                break
            idx += 1
        selected[key] = picked
    return selected


def render_evaluation_report_md(result: dict[str, Any]) -> str:
    """Render a comprehensive Vietnamese Markdown report for D05 evaluation."""
    exp = result["experiment"]
    overall = result["overall"]
    counts = overall["counts"]
    metrics = overall["metrics"]
    cm = overall["confusion_matrix"]
    diag = result["diagnostics"]

    lines: list[str] = [
        f"# Báo cáo đánh giá Detector (D05) — `{exp['experiment_id']}`",
        "",
        f"- **Thời điểm tạo:** `{result['generated_at']}`",
        f"- **Schema D05:** `{result['d05_schema_version']}`",
        f"- **Bộ lọc `detector_id`:** `{exp['detector_id_filter'] or 'Tất cả'}`",
        f"- **Quy ước `findings` rỗng:** `{exp['empty_findings_as']}`",
    ]
    if exp.get("notes"):
        lines.append(f"- **Ghi chú thí nghiệm:** {exp['notes']}")

    lines.extend(
        [
            "",
            "## 1. Tổng hợp kết quả chính (Bắt đúng / Bỏ sót / Báo nhầm / Chưa rõ)",
            "",
            "| Hạng mục | Số ca | Ghi chú |",
            "|---|---:|---|",
            f"| Tổng mẫu Ground Truth (đã duyệt) | {counts['total_ground_truth']} | Từ tập D02 |",
            f"| Số mẫu đánh giá hợp lệ | {counts['evaluated_samples']} | Đã trừ lỗi kỹ thuật và mẫu thiếu dự đoán |",
            f"| **Bắt đúng lỗi (True Positive)** | **{counts['true_positive']}** | GT=`false_premise`, Detector=`contradicted` |",
            f"| **Bỏ sót lỗi (False Negative)** | **{counts['false_negative']}** | GT=`false_premise`, Detector=`supported` |",
            f"| **Báo nhầm (False Positive)** | **{counts['false_positive']}** | GT=`correct`, Detector=`contradicted` |",
            f"| Đúng không báo nhầm (True Negative) | {counts['true_negative']} | GT=`correct`, Detector=`supported` |",
            f"| **Chưa rõ (Uncertain — tổng)** | **{counts['uncertain_total']}** | Trong đó: {counts['uncertain_on_false_premise']} trên ca lỗi, {counts['uncertain_on_correct']} trên ca đúng, {counts['unclear_matched']} khớp GT chưa rõ |",
            f"| Báo lỗi / Kết luận đúng trên GT chưa rõ | {counts['false_positive_on_unclear']} / {counts['correct_on_unclear']} | GT=`unclear` nhưng detector kết luận dứt khoát |",
            f"| Lỗi kỹ thuật (Technical Error) | {counts['technical_error']} | Tách riêng khỏi `uncertain` |",
            f"| Thiếu dự đoán (Missing Prediction) | {counts['missing_prediction']} | Mẫu có trong D02 nhưng chưa có trong đầu ra detector |",
            "",
            "## 2. Chỉ số định lượng",
            "",
            "| Chỉ số | Giá trị | Ý nghĩa |",
            "|---|---:|---|",
            f"| Precision (độ chính xác khi báo lỗi) | {_fmt_pct(metrics['precision'])} | `TP / (TP + FP)` |",
            f"| Recall (trên các ca quyết định dứt khoát) | {_fmt_pct(metrics['recall_decided'])} | `TP / (TP + FN)` |",
            f"| Recall nghiêm ngặt (tính cả ca chưa rõ) | {_fmt_pct(metrics['recall_strict'])} | `TP / Tổng GT false_premise` |",
            f"| F1-score (quyết định dứt khoát) | {_fmt_score(metrics['f1_decided'])} | Trung bình điều hòa Precision & Recall (decided) |",
            f"| F1-score (nghiêm ngặt) | {_fmt_score(metrics['f1_strict'])} | Trung bình điều hòa Precision & Recall (strict) |",
            f"| Tỷ lệ báo nhầm (False Alarm Rate) | {_fmt_pct(metrics['false_alarm_rate'])} | `FP / Tổng GT correct` |",
            f"| Tỷ lệ chưa rõ (Uncertain Rate) | {_fmt_pct(metrics['uncertain_rate'])} | `Uncertain / Tổng mẫu đánh giá hợp lệ` |",
            f"| Độ phủ quyết định (Coverage) | {_fmt_pct(metrics['coverage'])} | Tỷ lệ mẫu detector đưa ra kết luận dứt khoát |",
            f"| Độ chính xác 3 lớp (3-class Accuracy) | {_fmt_pct(metrics['accuracy_3class'])} | `(TP + TN + Unclear_matched) / Evaluated` |",
            "",
            "## 3. Ma trận nhầm lẫn (Ground Truth × Detector)",
            "",
            "| Ground Truth \\ Detector | `correct` (`supported`) | `false_premise` (`contradicted`) | `unclear` (`uncertain`) |",
            "|---|---:|---:|---:|",
        ]
    )
    for gt_label in GT_LABELS:
        row = cm[gt_label]
        lines.append(
            f"| `{gt_label}` | {row['correct']} | {row['false_premise']} | {row['unclear']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Kết quả theo từng Benchmark",
            "",
            "| Benchmark | Tổng GT | Bắt đúng (TP) | Bỏ sót (FN) | Báo nhầm (FP) | Đúng (TN) | Chưa rõ | Precision | Recall (strict) | F1 (strict) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ds_name, ds_stats in result["by_dataset"].items():
        c = ds_stats["counts"]
        m = ds_stats["metrics"]
        lines.append(
            f"| `{ds_name}` | {c['total_ground_truth']} | {c['true_positive']} | {c['false_negative']} | "
            f"{c['false_positive']} | {c['true_negative']} | {c['uncertain_total']} | "
            f"{_fmt_pct(m['precision'])} | {_fmt_pct(m['recall_strict'])} | {_fmt_score(m['f1_strict'])} |"
        )

    lines.extend(
        [
            "",
            "## 5. Chẩn đoán ghép dữ liệu (Join Diagnostics)",
            "",
            f"- Tổng số dự đoán đã đọc: **{diag['total_predictions_loaded']}**",
            f"- Số dự đoán khớp Ground Truth: **{diag['matched_predictions']}**",
            f"- Số dự đoán dư (không có trong tập GT): **{diag['unmatched_predictions_count']}**",
            f"- Số mẫu ghép qua fallback `sample_id`: **{diag['fallback_sample_id_matches_count']}**",
            "",
            "Xem bảng chi tiết từng mẫu tại `per_sample_results.csv` và bộ ví dụ đối chiếu nhóm tại `review_examples.md`.",
            "",
        ]
    )
    return "\n".join(lines)


def render_review_examples_md(
    experiment_id: str,
    selected_examples: dict[str, list[dict[str, Any]]],
) -> str:
    """Render curated review examples in Markdown for team walkthrough and comparison."""
    lines: list[str] = [
        f"# Ví dụ đối chiếu Detector (D05) — `{experiment_id}`",
        "",
        "Tài liệu này tổng hợp các ca tiêu biểu theo từng nhóm kết quả để cả nhóm đối chiếu trực tiếp giữa Ground Truth (D02) và kết luận của Detector (D03/D04).",
        "",
    ]
    for group_key, group_title in EXAMPLE_GROUPS:
        items = selected_examples.get(group_key, [])
        lines.append(f"## {group_title} ({len(items)} ví dụ)")
        lines.append("")
        if not items:
            lines.append("_Không có mẫu nào thuộc nhóm này trong lượt đánh giá._")
            lines.append("")
            continue

        for idx, row in enumerate(items, start=1):
            claims_str = " | ".join(row["claims"]) if row["claims"] else "(không có khẳng định)"
            ev_str = " | ".join(row["detector_evidence"]) if row["detector_evidence"] else "(không có bằng chứng)"
            lines.extend(
                [
                    f"### {idx}. `{row['record_uid']}` ({row['dataset_name']} · `{row['category']}`)",
                    "",
                    f"- **Mã mẫu (`sample_id`):** `{row['sample_id']}`",
                    f"- **Model VLM:** `{row['model_id']}`",
                    f"- **Ảnh (`image_ref`):** `{row['image_ref'] or 'N/A'}`",
                    f"- **Câu hỏi:** {_clean_text(row['question'])}",
                    f"- **Câu trả lời VLM:** {_clean_text(row['response'])}",
                    f"- **Nhãn D02 (Ground Truth):** `{row['gt_label']}` — *Lý do:* {_clean_text(row['gt_reason'])}",
                    f"- **Bằng chứng D02:** {_clean_text(row['gt_evidence'])}",
                    f"- **Kết luận Detector (`{row['detector_id'] or 'N/A'}`):** `{row['pred_verdict'] or 'N/A'}` → `{row['pred_label'] or 'N/A'}` (**{row['outcome_vi']}**)",
                    f"- **Khẳng định detector gắn cờ:** {_clean_text(claims_str)}",
                    f"- **Bằng chứng detector:** {_clean_text(ev_str)}",
                ]
            )
            if row.get("detector_error"):
                lines.append(f"- **Lỗi kỹ thuật:** `{row['detector_error']}`")
            lines.append("")
    return "\n".join(lines)


def write_evaluation_artifacts(
    result: dict[str, Any],
    output_dir: Path,
    *,
    max_examples_per_group: int = 3,
) -> dict[str, Path]:
    """Write all D05 deliverables into output_dir and return a map of created file paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    per_sample_rows = result["per_sample_rows"]

    # 1. evaluation_summary.json (without duplicating full per_sample_rows)
    summary_payload = {k: v for k, v in result.items() if k != "per_sample_rows"}
    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. per_sample_results.csv (UTF-8 with BOM for Excel compatibility on Windows)
    csv_path = output_dir / "per_sample_results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in per_sample_rows:
            flat = {col: row.get(col) for col in CSV_COLUMNS}
            flat["claims"] = " | ".join(row.get("claims") or [])
            flat["detector_evidence"] = " | ".join(row.get("detector_evidence") or [])
            writer.writerow(flat)

    # 3. per_sample_results.jsonl
    jsonl_path = output_dir / "per_sample_results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in per_sample_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 4. evaluation_report.md
    report_md_path = output_dir / "evaluation_report.md"
    report_md_path.write_text(render_evaluation_report_md(result), encoding="utf-8")

    # 5. review_examples.md & review_examples.json
    selected = select_review_examples(
        per_sample_rows, max_per_group=max_examples_per_group
    )
    examples_json_path = output_dir / "review_examples.json"
    examples_json_path.write_text(
        json.dumps(
            {
                "experiment_id": result["experiment"]["experiment_id"],
                "max_per_group": max_examples_per_group,
                "examples": selected,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    examples_md_path = output_dir / "review_examples.md"
    examples_md_path.write_text(
        render_review_examples_md(result["experiment"]["experiment_id"], selected),
        encoding="utf-8",
    )

    return {
        "summary_json": summary_path,
        "per_sample_csv": csv_path,
        "per_sample_jsonl": jsonl_path,
        "report_md": report_md_path,
        "examples_json": examples_json_path,
        "examples_md": examples_md_path,
    }
