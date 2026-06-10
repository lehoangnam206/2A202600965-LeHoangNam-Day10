from __future__ import annotations

from typing import Any

import pandas as pd

from core.config import Settings
from core.utils import write_json


def run_data_quality_checks(df: pd.DataFrame, settings: Settings, report_name: str) -> dict[str, Any]:
    """Tao bo data quality checks.

    Pseudo-code:
    1. Check row count.
    2. Check `paper_id` not null va unique.
    3. Check `title` not null.
    4. Check do dai `summary`.
    5. Check freshness bang `age_days`.
    6. Ghi ket qua vao `data/quality/`.
    """
    expected_min_rows = max(1, min(10, settings.max_results // 2))
    checks = [
        _check("row_count_positive", len(df) > 0, len(df), "> 0"),
        _check("row_count_minimum", len(df) >= expected_min_rows, len(df), f">= {expected_min_rows}"),
        _check("paper_id_not_null", _non_blank(df, "paper_id").all(), _blank_count(df, "paper_id"), "0 blank"),
        _check("paper_id_unique", not df["paper_id"].duplicated().any(), int(df["paper_id"].duplicated().sum()), "0 duplicates"),
        _check("title_not_blank", _non_blank(df, "title").all(), _blank_count(df, "title"), "0 blank"),
        _check(
            "summary_min_length",
            (pd.to_numeric(df.get("summary_chars"), errors="coerce").fillna(0) >= 40).all(),
            int((pd.to_numeric(df.get("summary_chars"), errors="coerce").fillna(0) < 40).sum()),
            "0 rows below 40 chars",
        ),
        _check("text_for_embedding_not_blank", _non_blank(df, "text_for_embedding").all(), _blank_count(df, "text_for_embedding"), "0 blank"),
        _check(
            "published_parseable",
            pd.to_datetime(df.get("published"), errors="coerce", utc=True).notna().all(),
            int(pd.to_datetime(df.get("published"), errors="coerce", utc=True).isna().sum()),
            "0 invalid dates",
        ),
        _check(
            "freshness_threshold",
            (pd.to_numeric(df.get("age_days"), errors="coerce").fillna(settings.freshness_threshold_days + 1) <= settings.freshness_threshold_days).all(),
            int((pd.to_numeric(df.get("age_days"), errors="coerce").fillna(settings.freshness_threshold_days + 1) > settings.freshness_threshold_days).sum()),
            f"0 rows older than {settings.freshness_threshold_days} days",
        ),
    ]
    failed = [check for check in checks if not check["passed"]]
    report = {
        "report_name": report_name,
        "total_rows": int(len(df)),
        "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": len(failed),
        "success": not failed,
        "checks": checks,
    }
    write_json(settings.paths.quality_dir / f"{report_name}_quality.json", report)
    return report


def build_freshness_report(df: pd.DataFrame, settings: Settings, report_path) -> dict[str, Any]:
    """Tong hop freshness report.

    Pseudo-code:
    1. Tim latest va oldest published date.
    2. Dem so dong stale.
    3. Tao payload:
       - latest_published
       - oldest_published
       - stale_rows
       - total_rows
       - is_fresh
    4. Ghi JSON report.
    """
    published = pd.to_datetime(df.get("published"), errors="coerce", utc=True)
    ages = pd.to_numeric(df.get("age_days"), errors="coerce")
    stale_mask = ages > settings.freshness_threshold_days
    report = {
        "total_rows": int(len(df)),
        "latest_published": _date_string(published.max()),
        "oldest_published": _date_string(published.min()),
        "stale_rows": int(stale_mask.fillna(True).sum()),
        "fresh_rows": int((~stale_mask.fillna(True)).sum()),
        "freshness_threshold_days": settings.freshness_threshold_days,
        "min_age_days": _number_or_none(ages.min()),
        "max_age_days": _number_or_none(ages.max()),
        "mean_age_days": _number_or_none(ages.mean()),
        "is_fresh": bool(len(df) > 0 and stale_mask.fillna(True).sum() == 0),
    }
    write_json(report_path, report)
    return report


def _check(name: str, passed: Any, observed: Any, expected: str) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "observed": observed,
        "expected": expected,
    }


def _non_blank(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df:
        return pd.Series([False] * len(df), index=df.index)
    return df[column].fillna("").astype(str).str.strip().ne("")


def _blank_count(df: pd.DataFrame, column: str) -> int:
    return int((~_non_blank(df, column)).sum())


def _date_string(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return str(value.date())


def _number_or_none(value: Any) -> float | int | None:
    if pd.isna(value):
        return None
    number = float(value)
    return int(number) if number.is_integer() else number
