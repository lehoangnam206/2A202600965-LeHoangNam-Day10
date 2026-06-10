from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from core.config import load_settings
from core.utils import read_json
from evaluation.testset import build_test_set
from ingestion.cleaning import build_clean_dataframe
from ingestion.corruption import corrupt_clean_dataframe
from ingestion.crossref import PaperRecord, parse_crossref_payload
from observability.quality import build_freshness_report, run_data_quality_checks


def test_parse_crossref_payload_extracts_normalized_record() -> None:
    payload = {
        "message": {
            "items": [
                {
                    "DOI": "10.1234/example",
                    "title": ["  Example   RAG Paper  "],
                    "abstract": "<jats:p>This paper studies retrieval augmented generation with observable data quality.</jats:p>",
                    "author": [{"given": "Ada", "family": "Lovelace"}],
                    "subject": ["Computer Science", "Information Retrieval"],
                    "published": {"date-parts": [[2026, 5, 20]]},
                    "indexed": {"date-time": "2026-05-21T00:00:00Z"},
                    "URL": "https://doi.org/10.1234/example",
                    "link": [{"content-type": "application/pdf", "URL": "https://example.com/paper.pdf"}],
                },
                {"DOI": "10.1234/bad", "title": ["Missing abstract"]},
            ]
        }
    }

    records = parse_crossref_payload(payload)

    assert len(records) == 1
    assert records[0].paper_id == "10.1234/example"
    assert records[0].title == "Example RAG Paper"
    assert "<jats" not in records[0].summary
    assert records[0].authors == ["Ada Lovelace"]
    assert records[0].published == "2026-05-20"
    assert records[0].pdf_url == "https://example.com/paper.pdf"


def test_clean_dataframe_dedupes_and_builds_embedding_text() -> None:
    records = [
        _record("10.1/a", "New Paper", "2026-05-01"),
        _record("10.1/a", "Duplicate Paper", "2026-05-02"),
        _record("10.1/b", "Second Paper", "2026-04-01"),
    ]

    df = build_clean_dataframe(records, run_date=datetime(2026, 6, 10, tzinfo=UTC))

    assert len(df) == 2
    assert list(df["paper_id"]) == ["10.1/a", "10.1/b"]
    assert df.loc[0, "age_days"] == 40
    assert "Title: New Paper" in df.loc[0, "text_for_embedding"]
    assert df.loc[0, "authors_joined"] == "Ada Lovelace"


def test_build_test_set_writes_expected_question_schema(tmp_path) -> None:
    df = build_clean_dataframe(
        [_record("10.1/a", "New Paper", "2026-05-01"), _record("10.1/b", "Second Paper", "2026-04-01")],
        run_date=datetime(2026, 6, 10, tzinfo=UTC),
    )

    samples = build_test_set(df, tmp_path / "test_set.json")

    assert len(samples) == 8
    assert samples[0]["id"] == "q001"
    assert samples[0]["question_type"] == "summary"
    assert "'New Paper'" in samples[0]["question"]
    assert samples[0]["ground_truth_doc_ids"] == ["10.1/a"]
    assert read_json(tmp_path / "test_set.json") == samples


def test_quality_and_freshness_reports_flag_bad_data(tmp_path) -> None:
    settings = load_settings(project_dir=tmp_path)
    df = pd.DataFrame(
        [
            {
                "paper_id": "10.1/a",
                "title": "Good title",
                "summary": "Long enough summary for quality validation to pass on this row.",
                "summary_chars": 62,
                "published": "2026-05-01",
                "age_days": 40,
                "text_for_embedding": "Title: Good title Summary: Long enough summary",
            },
            {
                "paper_id": "10.1/a",
                "title": "",
                "summary": "",
                "summary_chars": 0,
                "published": "2016-01-01",
                "age_days": 3650,
                "text_for_embedding": "",
            },
        ]
    )

    quality = run_data_quality_checks(df, settings=settings, report_name="unit")
    freshness = build_freshness_report(df, settings=settings, report_path=tmp_path / "freshness.json")

    assert quality["success"] is False
    assert quality["failed_checks"] >= 3
    assert freshness["is_fresh"] is False
    assert freshness["stale_rows"] == 1
    assert (settings.paths.quality_dir / "unit_quality.json").exists()


def test_corruption_flow_creates_expected_damage(tmp_path) -> None:
    df = build_clean_dataframe(
        [_record(f"10.1/{index}", f"Paper {index}", f"2026-05-{index + 1:02d}") for index in range(8)],
        run_date=datetime(2026, 6, 10, tzinfo=UTC),
    )

    corrupted = corrupt_clean_dataframe(df, tmp_path / "corruption_log.json")

    assert len(corrupted) >= len(df) - 2
    assert corrupted["paper_id"].duplicated().any()
    assert (corrupted["summary_chars"] < 40).any()
    assert (pd.to_numeric(corrupted["age_days"], errors="coerce") > 1000).any()
    assert read_json(tmp_path / "corruption_log.json")["operations"]


def _record(paper_id: str, title: str, published: str) -> PaperRecord:
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        summary=(
            "This is a sufficiently detailed abstract about retrieval augmented generation, "
            "data pipelines, and observability for testing."
        ),
        authors=["Ada Lovelace"],
        categories=["Computer Science"],
        primary_category="Computer Science",
        published=published,
        updated=published,
        abs_url=f"https://doi.org/{paper_id}",
        pdf_url="",
        comment="",
    )
