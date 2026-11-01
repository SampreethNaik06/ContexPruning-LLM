"""Company and reporting-period filters for financial document retrieval."""

from __future__ import annotations

import re
from typing import Any

from .traversal_types import normalize_token


COMPANIES: dict[str, dict[str, Any]] = {
    "info_edge": {
        "display": "Info Edge",
        "aliases": ("info edge", "infoedge", "info edge india", "naukri"),
    },
    "jindal_stainless": {
        "display": "Jindal Stainless",
        "aliases": ("jindal stainless", "jindal"),
    },
    "nykaa": {
        "display": "Nykaa",
        "aliases": ("nykaa", "fsn e-commerce", "fsn ecommerce"),
    },
    "tata_consumer": {
        "display": "Tata Consumer Products",
        "aliases": ("tata consumer products", "tata consumer", "tcpl"),
    },
}

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2,
    "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_NAMES = {
    1: ("january", "jan"), 2: ("february", "feb"), 3: ("march", "mar"),
    4: ("april", "apr"), 5: ("may",), 6: ("june", "jun"),
    7: ("july", "jul"), 8: ("august", "aug"),
    9: ("september", "sept", "sep"), 10: ("october", "oct"),
    11: ("november", "nov"), 12: ("december", "dec"),
}


def _contains_phrase(text: str, phrase: str) -> bool:
    normalized_text = f" {normalize_token(text)} "
    normalized_phrase = f" {normalize_token(phrase)} "
    return normalized_phrase.strip() in normalized_text


def company_key_from_query(query: str) -> str | None:
    """Return a known company only when its full alias appears in the query."""
    matches = [
        (len(alias), key)
        for key, details in COMPANIES.items()
        for alias in details["aliases"]
        if _contains_phrase(query, alias)
    ]
    return max(matches)[1] if matches else None


def filter_period_entity_anchors(anchors: list[str]) -> list[str]:
    """Keep temporal/date tokens out of graph entity matching."""
    temporal_terms = {
        "quarter", "quarters", "ended", "ending", "year", "years", "fy",
        "fiscal", "q1", "q2", "q3", "q4", *_MONTHS.keys(),
    }
    return [
        anchor for anchor in anchors
        if not any(char.isdigit() for char in anchor)
        and not temporal_terms.intersection(normalize_token(anchor).split())
    ]


def company_key_from_source(source_name: str) -> str | None:
    """Identify the company from the stable company prefix in corpus filenames."""
    prefix = re.split(r"[_\s]+20\d{2}_Q[1-4](?=[_.\s-]|$)", source_name, maxsplit=1)[0]
    prefix_key = normalize_token(prefix)
    for key, details in COMPANIES.items():
        if any(
            prefix_key == normalize_token(alias)
            or prefix_key.startswith(normalize_token(alias) + " ")
            for alias in details["aliases"]
        ):
            return key
    return None


def report_period_from_source(source_name: str) -> tuple[int, int] | None:
    match = re.search(
        r"(?<!\d)(20\d{2})_Q([1-4])(?=[_.\s-]|$)",
        source_name, re.IGNORECASE,
    )
    return (int(match.group(1)), int(match.group(2))) if match else None


def page_mentions_report_period(
    text: str, period: tuple[int, int] | None,
) -> bool:
    """Check whether OCR page text explicitly labels the requested quarter end."""
    if period is None:
        return False
    fiscal_year, quarter = period
    calendar_year = fiscal_year if quarter == 4 else fiscal_year - 1
    month = {1: 6, 2: 9, 3: 12, 4: 3}[quarter]
    day = {3: 31, 6: 30, 9: 30, 12: 31}[month]
    month_names = _MONTH_NAMES[month]
    compact = re.sub(r"[^a-z0-9]", "", text.casefold())
    labels = {
        f"{day:02d}{month:02d}{calendar_year}",
        f"{month:02d}{day:02d}{calendar_year}",
        *(f"{name}{day}{calendar_year}" for name in month_names),
        *(f"{day}{name}{calendar_year}" for name in month_names),
    }
    return any(label in compact for label in labels)


def requested_report_period(query: str) -> tuple[int, int] | None:
    """Map FY and calendar quarter wording to the corpus FY/Q filename scheme."""
    normalized = normalize_token(query)

    quarter_match = re.search(r"\bq([1-4])\s*(?:fy\s*)?(20\d{2}|\d{2})\b", normalized)
    if quarter_match:
        year_text = quarter_match.group(2)
        year = 2000 + int(year_text) if len(year_text) == 2 else int(year_text)
        return year, int(quarter_match.group(1))

    fy_match = re.search(r"\bfy\s*(20\d{2}|\d{2})\b", normalized)
    if not fy_match:
        fy_match = re.search(r"\bfinancial year\s*(20\d{2}|\d{2})\b", normalized)
    fy_year = None
    if fy_match:
        year_text = fy_match.group(1)
        fy_year = 2000 + int(year_text) if len(year_text) == 2 else int(year_text)

    month_pattern = "|".join(sorted(_MONTHS, key=len, reverse=True))
    calendar_quarter = re.search(
        rf"\b(?:quarter|qtr)\b[^.?!]{{0,35}}?\b({month_pattern})\s+(20\d{{2}})\b",
        normalized,
    )
    if calendar_quarter:
        month = _MONTHS[calendar_quarter.group(1)]
        year = int(calendar_quarter.group(2))
        if month in (4, 5, 6):
            return year + 1, 1
        if month in (7, 8, 9):
            return year + 1, 2
        if month in (10, 11, 12):
            return year + 1, 3
        if month in (1, 2, 3):
            return year, 4

    if fy_year:
        return fy_year, 4

    ended_date = re.search(
        r"\b(?:year|fy)\b[^.?!]{0,30}?\b31\s+mar(?:ch)?\s+(20\d{2})\b",
        normalized,
    )
    if ended_date:
        return int(ended_date.group(1)), 4
    return None


def financial_document_scope(
    state: dict[str, Any], query: str,
) -> tuple[set[str], dict[str, Any]]:
    """Resolve query company and period to matching corpus document IDs."""
    company_key = company_key_from_query(query)
    period = requested_report_period(query)
    documents = state.get("documents", {})
    company_documents = {
        document_id: document
        for document_id, document in documents.items()
        if company_key is None
        or company_key_from_source(document.get("source_name", "")) == company_key
    }
    primary_period_documents = {
        document_id: document
        for document_id, document in company_documents.items()
        if period is not None
        and report_period_from_source(document.get("source_name", "")) == period
    }
    period_documents = {
        document_id: document
        for document_id, document in company_documents.items()
        if period is None or document_id in primary_period_documents
    }
    comparative_documents = {}
    if period is not None:
        for document_id, document in company_documents.items():
            source_period = report_period_from_source(document.get("source_name", ""))
            if source_period is None or source_period <= period:
                continue
            text = document.get("text", "")
            pages = re.split(r"(?=\[Page\s+\d+\])", text, flags=re.IGNORECASE)
            if any(page_mentions_report_period(page, period) for page in pages):
                comparative_documents[document_id] = document

    selected = (
        period_documents | comparative_documents
        if period is not None else company_documents
    )
    return set(selected), {
        "company_key": company_key,
        "period": period,
        "primary_document_ids": set(primary_period_documents),
    }
