from __future__ import annotations

from datetime import UTC, datetime
from typing import Iterable

import pandas as pd

from core.utils import compact_join, normalize_whitespace
from ingestion.crossref import PaperRecord


def build_clean_dataframe(records: list[PaperRecord], run_date: datetime) -> pd.DataFrame:
    """Clean raw records thanh dataframe san sang de embed.

    Pseudo-code:
    1. Normalize title, summary, authors, categories.
    2. Parse published/updated date.
    3. Tinh age_days.
    4. Tao cot helper:
       - authors_joined
       - categories_joined
       - summary_chars
       - text_for_embedding
    5. Drop duplicates va filter row xau.
    6. Sort dataframe va return.
    """
    rows: list[dict] = []
    run_day = _as_utc_date(run_date)

    for record in records:
        paper_id = normalize_whitespace(record.paper_id)
        title = normalize_whitespace(record.title)
        summary = normalize_whitespace(record.summary)
        published_date = _parse_date(record.published)
        updated_date = _parse_date(record.updated) or published_date

        if not paper_id or len(title) < 5 or len(summary) < 40 or published_date is None:
            continue

        authors = _clean_list(record.authors)
        categories = _clean_list(record.categories)
        if not authors:
            authors = ["Unknown author"]
        if not categories:
            categories = [normalize_whitespace(record.primary_category) or "Uncategorized"]

        published = published_date.isoformat()
        updated = (updated_date or published_date).isoformat()
        age_days = (run_day - published_date).days
        authors_joined = compact_join(authors)
        categories_joined = compact_join(categories)

        rows.append(
            {
                "paper_id": paper_id,
                "title": title,
                "summary": summary,
                "authors": authors,
                "categories": categories,
                "primary_category": categories[0],
                "published": published,
                "updated": updated,
                "age_days": int(age_days),
                "summary_chars": len(summary),
                "authors_joined": authors_joined,
                "categories_joined": categories_joined,
                "abs_url": normalize_whitespace(record.abs_url),
                "pdf_url": normalize_whitespace(record.pdf_url),
                "comment": normalize_whitespace(record.comment),
                "text_for_embedding": _build_text_for_embedding(
                    title=title,
                    authors_joined=authors_joined,
                    published=published,
                    categories_joined=categories_joined,
                    summary=summary,
                ),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "paper_id",
                "title",
                "summary",
                "authors",
                "categories",
                "primary_category",
                "published",
                "updated",
                "age_days",
                "summary_chars",
                "authors_joined",
                "categories_joined",
                "abs_url",
                "pdf_url",
                "comment",
                "text_for_embedding",
            ]
        )

    df = pd.DataFrame(rows)
    df["_paper_id_key"] = df["paper_id"].str.lower()
    df = df.drop_duplicates(subset=["_paper_id_key"], keep="first").drop(columns=["_paper_id_key"])
    df = df.sort_values(["published", "title"], ascending=[False, True]).reset_index(drop=True)
    return df


def _as_utc_date(value: datetime):
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).date()


def _parse_date(value: str):
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed.date()


def _clean_list(values: Iterable[str]) -> list[str]:
    cleaned: list[str] = []
    for value in values or []:
        item = normalize_whitespace(str(value or ""))
        if item and item not in cleaned:
            cleaned.append(item)
    return cleaned


def _build_text_for_embedding(
    *,
    title: str,
    authors_joined: str,
    published: str,
    categories_joined: str,
    summary: str,
) -> str:
    return normalize_whitespace(
        "\n".join(
            [
                f"Title: {title}",
                f"Authors: {authors_joined}",
                f"Published: {published}",
                f"Categories: {categories_joined}",
                f"Summary: {summary}",
            ]
        )
    )
