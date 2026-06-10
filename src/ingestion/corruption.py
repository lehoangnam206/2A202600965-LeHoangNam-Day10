from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from core.utils import normalize_whitespace, write_json


def corrupt_clean_dataframe(df: pd.DataFrame, output_log_path) -> pd.DataFrame:
    """Simulate nhieu dang data corruption.

    Pseudo-code:
    1. Drop mot so latest records.
    2. Blank summary o mot so dong.
    3. Inject noise vao text.
    4. Lam title bi truncate.
    5. Lam published date cu di.
    6. Add duplicate rows.
    7. Rebuild `text_for_embedding`.
    8. Ghi corruption log vao output_log_path.
    """
    if df.empty:
        write_json(output_log_path, {"operations": [], "input_rows": 0, "output_rows": 0})
        return df.copy()

    corrupted = df.copy(deep=True).sort_values(["published", "title"], ascending=[False, True]).reset_index(drop=True)
    operations: list[dict] = []

    drop_count = max(1, min(2, len(corrupted) // 6 or 1))
    dropped = corrupted.head(drop_count).copy()
    operations.append(
        {
            "type": "drop_latest_records",
            "count": int(len(dropped)),
            "paper_ids": dropped["paper_id"].astype(str).tolist(),
        }
    )
    corrupted = corrupted.iloc[drop_count:].reset_index(drop=True)

    blank_indices = list(corrupted.index[: min(2, len(corrupted))])
    if blank_indices:
        operations.append(
            {
                "type": "blank_summary",
                "paper_ids": corrupted.loc[blank_indices, "paper_id"].astype(str).tolist(),
            }
        )
        corrupted.loc[blank_indices, "summary"] = ""

    noise_indices = list(corrupted.index[2 : min(4, len(corrupted))])
    if noise_indices:
        noise = " unrelated telemetry checksum NULL NULL lorem ipsum drift"
        operations.append(
            {
                "type": "inject_summary_noise",
                "paper_ids": corrupted.loc[noise_indices, "paper_id"].astype(str).tolist(),
            }
        )
        corrupted.loc[noise_indices, "summary"] = corrupted.loc[noise_indices, "summary"].astype(str) + noise

    title_indices = list(corrupted.index[4 : min(6, len(corrupted))])
    if title_indices:
        operations.append(
            {
                "type": "truncate_title",
                "paper_ids": corrupted.loc[title_indices, "paper_id"].astype(str).tolist(),
            }
        )
        for index in title_indices:
            title = str(corrupted.at[index, "title"])
            corrupted.at[index, "title"] = normalize_whitespace(title[: max(12, len(title) // 3)] + "...")

    stale_indices = list(corrupted.index[-min(2, len(corrupted)) :])
    stale_date = (datetime.now(UTC).date() - timedelta(days=3650)).isoformat()
    if stale_indices:
        operations.append(
            {
                "type": "stale_publication_date",
                "paper_ids": corrupted.loc[stale_indices, "paper_id"].astype(str).tolist(),
                "published": stale_date,
            }
        )
        corrupted.loc[stale_indices, "published"] = stale_date
        corrupted.loc[stale_indices, "updated"] = stale_date

    duplicate_count = min(2, len(corrupted))
    if duplicate_count:
        duplicates = corrupted.head(duplicate_count).copy()
        operations.append(
            {
                "type": "duplicate_rows",
                "count": int(duplicate_count),
                "paper_ids": duplicates["paper_id"].astype(str).tolist(),
            }
        )
        corrupted = pd.concat([corrupted, duplicates], ignore_index=True)

    corrupted = _rebuild_derived_columns(corrupted)
    write_json(
        output_log_path,
        {
            "input_rows": int(len(df)),
            "output_rows": int(len(corrupted)),
            "operations": operations,
        },
    )
    return corrupted


def _rebuild_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    rebuilt = df.copy()
    today = datetime.now(UTC).date()
    published = pd.to_datetime(rebuilt["published"], errors="coerce", utc=True)
    rebuilt["age_days"] = published.map(lambda value: (today - value.date()).days if pd.notna(value) else None)
    rebuilt["summary"] = rebuilt["summary"].fillna("").astype(str).map(normalize_whitespace)
    rebuilt["title"] = rebuilt["title"].fillna("").astype(str).map(normalize_whitespace)
    rebuilt["summary_chars"] = rebuilt["summary"].str.len()
    rebuilt["authors_joined"] = rebuilt["authors_joined"].fillna("").astype(str).map(normalize_whitespace)
    rebuilt["categories_joined"] = rebuilt["categories_joined"].fillna("").astype(str).map(normalize_whitespace)
    rebuilt["text_for_embedding"] = rebuilt.apply(_compose_text, axis=1)
    return rebuilt


def _compose_text(row: pd.Series) -> str:
    return normalize_whitespace(
        "\n".join(
            [
                f"Title: {row.get('title', '')}",
                f"Authors: {row.get('authors_joined', '')}",
                f"Published: {row.get('published', '')}",
                f"Categories: {row.get('categories_joined', '')}",
                f"Summary: {row.get('summary', '')}",
            ]
        )
    )
