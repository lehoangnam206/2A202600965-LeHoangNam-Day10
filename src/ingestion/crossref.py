from __future__ import annotations

from dataclasses import asdict, dataclass
from html import unescape
from pathlib import Path
import re
import time
from typing import Any

from core.config import Settings
from core.utils import normalize_whitespace, read_json, write_json

import requests


CROSSREF_API_URL = "https://api.crossref.org/works"


@dataclass(frozen=True)
class PaperRecord:
    paper_id: str
    title: str
    summary: str
    authors: list[str]
    categories: list[str]
    primary_category: str
    published: str
    updated: str
    abs_url: str
    pdf_url: str
    comment: str


def parse_crossref_payload(payload: dict) -> list[PaperRecord]:
    """Parse Crossref payload thanh list PaperRecord.

    Pseudo-code:
    1. Duyet `payload["message"]["items"]`.
    2. Lay DOI, title, abstract, authors, subject, dates, URLs.
    3. Chuan hoa text va bo record khong hop le.
    4. Tra ve list `PaperRecord`.
    """
    records: list[PaperRecord] = []
    items = payload.get("message", {}).get("items", [])
    if not isinstance(items, list):
        return records

    for item in items:
        if not isinstance(item, dict):
            continue

        paper_id = normalize_whitespace(str(item.get("DOI") or ""))
        title = _first_text(item.get("title"))
        summary = _clean_abstract(str(item.get("abstract") or ""))
        published = _extract_date(item)

        if not paper_id or not title or not summary or not published:
            continue

        categories = _extract_categories(item)
        records.append(
            PaperRecord(
                paper_id=paper_id,
                title=title,
                summary=summary,
                authors=_extract_authors(item.get("author", [])),
                categories=categories,
                primary_category=categories[0] if categories else "",
                published=published,
                updated=_extract_updated_date(item) or published,
                abs_url=normalize_whitespace(str(item.get("URL") or f"https://doi.org/{paper_id}")),
                pdf_url=_extract_pdf_url(item),
                comment=_extract_comment(item),
            )
        )
    return records


def fetch_source_records(settings: Settings) -> list[PaperRecord]:
    """Goi source API, luu raw response, parse thanh records.

    Pseudo-code:
    1. Tao params tu `settings.source_query`, `settings.source_filter`, `settings.max_results`.
    2. Goi API voi retry cho cac status code nhu 429/503.
    3. Luu raw response vao `settings.paths.raw_api_response`.
    4. Parse payload bang `parse_crossref_payload`.
    5. Luu records vao `settings.paths.raw_records_json`.
    """
    params = {
        "query": settings.source_query,
        "filter": settings.source_filter,
        "rows": settings.max_results,
    }
    headers = {
        "User-Agent": "day10-data-observability-lab/0.1 (mailto:student@example.com)",
    }

    last_error: Exception | None = None
    response_payload: dict[str, Any] | None = None
    for attempt in range(4):
        try:
            response = requests.get(
                CROSSREF_API_URL,
                params=params,
                headers=headers,
                timeout=30,
            )
            if response.status_code in {429, 500, 502, 503, 504}:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            response_payload = response.json()
            break
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(2**attempt)

    if response_payload is None:
        raise RuntimeError(f"Crossref fetch failed after retries: {last_error}")

    write_json(settings.paths.raw_api_response, response_payload)
    records = parse_crossref_payload(response_payload)
    if not records:
        raise RuntimeError("Crossref returned no usable records after parsing.")
    write_json(settings.paths.raw_records_json, [asdict(record) for record in records])
    return records


def load_raw_records(path: Path) -> list[PaperRecord]:
    """Doc JSON snapshot va map thanh `PaperRecord`."""
    payload = read_json(path)
    return [PaperRecord(**item) for item in payload]


def _first_text(value: Any) -> str:
    if isinstance(value, list):
        return normalize_whitespace(" ".join(str(item) for item in value if item))
    return normalize_whitespace(str(value or ""))


def _clean_abstract(value: str) -> str:
    without_tags = re.sub(r"<[^>]+>", " ", unescape(value))
    return normalize_whitespace(without_tags)


def _extract_authors(authors_payload: Any) -> list[str]:
    authors: list[str] = []
    if not isinstance(authors_payload, list):
        return authors
    for author in authors_payload:
        if not isinstance(author, dict):
            continue
        name = author.get("name")
        if not name:
            name = " ".join(part for part in [author.get("given"), author.get("family")] if part)
        cleaned = normalize_whitespace(str(name or ""))
        if cleaned and cleaned not in authors:
            authors.append(cleaned)
    return authors


def _extract_categories(item: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    for subject in item.get("subject") or []:
        cleaned = normalize_whitespace(str(subject or ""))
        if cleaned:
            candidates.append(cleaned)
    if not candidates and item.get("type"):
        candidates.append(normalize_whitespace(str(item["type"])))
    if not candidates:
        container_title = _first_text(item.get("container-title"))
        if container_title:
            candidates.append(container_title)
    return list(dict.fromkeys(candidates))


def _date_from_parts(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    date_parts = value.get("date-parts")
    if not date_parts or not isinstance(date_parts, list) or not date_parts[0]:
        return ""
    parts = list(date_parts[0])
    if not parts:
        return ""
    year = int(parts[0])
    month = int(parts[1]) if len(parts) > 1 else 1
    day = int(parts[2]) if len(parts) > 2 else 1
    return f"{year:04d}-{month:02d}-{day:02d}"


def _extract_date(item: dict[str, Any]) -> str:
    for key in ("published", "published-print", "published-online", "issued", "created"):
        value = _date_from_parts(item.get(key))
        if value:
            return value
    return ""


def _extract_updated_date(item: dict[str, Any]) -> str:
    for key in ("updated", "deposited", "indexed"):
        value = item.get(key)
        if isinstance(value, dict) and value.get("date-time"):
            return str(value["date-time"])[:10]
        parsed = _date_from_parts(value)
        if parsed:
            return parsed
    return ""


def _extract_pdf_url(item: dict[str, Any]) -> str:
    for link in item.get("link") or []:
        if not isinstance(link, dict):
            continue
        url = str(link.get("URL") or "")
        content_type = str(link.get("content-type") or "").lower()
        if "pdf" in content_type or url.lower().endswith(".pdf"):
            return normalize_whitespace(url)
    return ""


def _extract_comment(item: dict[str, Any]) -> str:
    pieces = [
        _first_text(item.get("subtitle")),
        normalize_whitespace(str(item.get("publisher") or "")),
        _first_text(item.get("container-title")),
    ]
    return normalize_whitespace("; ".join(piece for piece in pieces if piece))
