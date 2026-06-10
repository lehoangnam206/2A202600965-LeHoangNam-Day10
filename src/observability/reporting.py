from __future__ import annotations

from typing import Any

from core.utils import write_text


def generate_phase1_report(
    report_path,
    source_summary: dict[str, Any],
    metrics: dict[str, Any],
    quality: dict[str, Any],
    freshness: dict[str, Any],
) -> None:
    """Viet markdown report cho baseline phase.

    Pseudo-code:
    1. Gom source summary.
    2. In metrics retrieval/evaluation.
    3. In data quality va freshness.
    4. Ghi markdown vao report_path.
    """
    lines = [
        "# Day 10 Phase 1 Baseline Report",
        "",
        "## Source",
        f"- Source: {source_summary.get('source_api', 'unknown')}",
        f"- Query: `{source_summary.get('query', '')}`",
        f"- Filter: `{source_summary.get('filter', '')}`",
        f"- Raw records: {source_summary.get('raw_records', 0)}",
        f"- Clean records: {source_summary.get('clean_records', 0)}",
        "",
        "## Evaluation Metrics",
        _metrics_table({"baseline": metrics}),
        "",
        "## Data Quality",
        f"- Success: {_yes_no(quality.get('success'))}",
        f"- Passed checks: {quality.get('passed_checks', 0)}/{quality.get('total_checks', 0)}",
        f"- Failed checks: {quality.get('failed_checks', 0)}",
        "",
        "## Freshness",
        f"- Fresh: {_yes_no(freshness.get('is_fresh'))}",
        f"- Latest published: {freshness.get('latest_published')}",
        f"- Oldest published: {freshness.get('oldest_published')}",
        f"- Stale rows: {freshness.get('stale_rows', 0)}/{freshness.get('total_rows', 0)}",
        "",
        "## Artifact Paths",
        f"- Raw response: `{source_summary.get('raw_response_path', '')}`",
        f"- Raw records: `{source_summary.get('raw_records_path', '')}`",
        f"- Clean dataset: `{source_summary.get('clean_csv_path', '')}`",
        f"- Evaluation set: `{source_summary.get('testset_path', '')}`",
    ]
    write_text(report_path, "\n".join(lines) + "\n")


def generate_corruption_report(
    report_path,
    baseline_metrics: dict[str, Any],
    corrupted_metrics: dict[str, Any],
    repaired_metrics: dict[str, Any],
    corrupted_quality: dict[str, Any],
    repaired_quality: dict[str, Any],
    corrupted_freshness: dict[str, Any],
    repaired_freshness: dict[str, Any],
) -> None:
    """Viet markdown report so sanh baseline/corrupted/repaired."""
    comparison = {
        "baseline": baseline_metrics,
        "corrupted": corrupted_metrics,
        "repaired": repaired_metrics,
    }
    lines = [
        "# Data Corruption Impact Report",
        "",
        "## Evaluation Comparison",
        _metrics_table(comparison),
        "",
        "## Metric Deltas",
        _delta_table(baseline_metrics, corrupted_metrics, repaired_metrics),
        "",
        "## Corrupted Data Quality",
        f"- Success: {_yes_no(corrupted_quality.get('success'))}",
        f"- Failed checks: {corrupted_quality.get('failed_checks', 0)}",
        f"- Fresh: {_yes_no(corrupted_freshness.get('is_fresh'))}",
        f"- Stale rows: {corrupted_freshness.get('stale_rows', 0)}/{corrupted_freshness.get('total_rows', 0)}",
        "",
        "## Repaired Data Quality",
        f"- Success: {_yes_no(repaired_quality.get('success'))}",
        f"- Failed checks: {repaired_quality.get('failed_checks', 0)}",
        f"- Fresh: {_yes_no(repaired_freshness.get('is_fresh'))}",
        f"- Stale rows: {repaired_freshness.get('stale_rows', 0)}/{repaired_freshness.get('total_rows', 0)}",
        "",
        "## Summary",
        (
            "- Corruption should reduce retrieval or answer quality because recent records are removed, "
            "summaries are damaged, titles are truncated, stale dates are injected, and duplicate IDs are added."
        ),
        "- Repair rebuilds the clean dataset from raw records and should recover the baseline quality profile.",
    ]
    write_text(report_path, "\n".join(lines) + "\n")


def _metrics_table(metrics_by_name: dict[str, dict[str, Any]]) -> str:
    rows = [
        "| Run | Samples | Retrieval Hit Rate | Mean Token F1 | Judge Accuracy | Mean Judge Score | Ragas |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, metrics in metrics_by_name.items():
        rows.append(
            "| "
            f"{name} | "
            f"{metrics.get('samples', 0)} | "
            f"{_fmt(metrics.get('retrieval_hit_rate'))} | "
            f"{_fmt(metrics.get('mean_token_f1'))} | "
            f"{_fmt(metrics.get('judge_accuracy'))} | "
            f"{_fmt(metrics.get('mean_judge_score'))} | "
            f"{_ragas_status(metrics.get('ragas'))} |"
        )
    return "\n".join(rows)


def _delta_table(
    baseline_metrics: dict[str, Any],
    corrupted_metrics: dict[str, Any],
    repaired_metrics: dict[str, Any],
) -> str:
    rows = [
        "| Metric | Corrupted - Baseline | Repaired - Baseline |",
        "| --- | ---: | ---: |",
    ]
    for key in ("retrieval_hit_rate", "mean_token_f1", "judge_accuracy", "mean_judge_score"):
        rows.append(
            "| "
            f"{key} | "
            f"{_fmt_delta(corrupted_metrics.get(key), baseline_metrics.get(key))} | "
            f"{_fmt_delta(repaired_metrics.get(key), baseline_metrics.get(key))} |"
        )
    return "\n".join(rows)


def _fmt(value: Any) -> str:
    if isinstance(value, int | float):
        return f"{value:.3f}"
    return "n/a"


def _fmt_delta(value: Any, baseline: Any) -> str:
    if isinstance(value, int | float) and isinstance(baseline, int | float):
        return f"{value - baseline:+.3f}"
    return "n/a"


def _yes_no(value: Any) -> str:
    return "yes" if bool(value) else "no"


def _ragas_status(value: Any) -> str:
    if isinstance(value, dict) and "skipped" in value:
        return "skipped"
    if isinstance(value, dict) and "error" in value:
        return "error"
    if value:
        return "available"
    return "n/a"
