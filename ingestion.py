"""
ingestion.py
============
Extracts clean, readable text from:
  * public URLs (via trafilatura)
  * uploaded .txt files
  * uploaded .pdf files (via PyMuPDF, page-by-page so we can cite page numbers)

All callers receive an IngestionResult so error handling is explicit and
user-facing messages never leak a stack trace into the UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import trafilatura


@dataclass
class ExtractedUnit:
    """One logical unit of source text (page of a PDF, one URL, one .txt file)."""
    text: str
    source: str               # display name — URL or filename
    page: Optional[int] = None  # page number for PDFs, None otherwise


@dataclass
class IngestionResult:
    ok: bool
    units: List[ExtractedUnit] = field(default_factory=list)
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# URL
# ---------------------------------------------------------------------------
def extract_from_url(url: str) -> IngestionResult:
    url = (url or "").strip()
    if not url:
        return IngestionResult(ok=False, error="Please provide a URL.")
    if not (url.startswith("http://") or url.startswith("https://")):
        return IngestionResult(ok=False, error="URL must start with http:// or https://.")

    try:
        downloaded = trafilatura.fetch_url(url)
    except Exception as exc:  # network / TLS / DNS errors
        return IngestionResult(ok=False, error=f"Network error while fetching URL: {exc}")

    if not downloaded:
        return IngestionResult(
            ok=False,
            error=(
                "Could not fetch the page. The link may be invalid, "
                "return a 403/404, or time out."
            ),
        )

    try:
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )
    except Exception as exc:
        return IngestionResult(ok=False, error=f"Failed to extract readable text: {exc}")

    if not text or not text.strip():
        return IngestionResult(
            ok=False,
            error=(
                "No readable article text found on this page. "
                "It may be JavaScript-rendered, a login wall, or non-article content."
            ),
        )

    return IngestionResult(
        ok=True,
        units=[ExtractedUnit(text=text.strip(), source=url, page=None)],
    )


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------
def extract_from_txt(file_bytes: bytes, filename: str) -> IngestionResult:
    try:
        text = file_bytes.decode("utf-8", errors="replace").strip()
    except Exception as exc:
        return IngestionResult(ok=False, error=f"Could not read .txt file: {exc}")

    if not text:
        return IngestionResult(ok=False, error="The .txt file is empty.")

    return IngestionResult(
        ok=True,
        units=[ExtractedUnit(text=text, source=filename, page=None)],
    )


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def extract_from_pdf(file_bytes: bytes, filename: str) -> IngestionResult:
    try:
        import pymupdf  # PyMuPDF
    except ImportError:
        return IngestionResult(
            ok=False,
            error="PyMuPDF is not installed. Run: pip install pymupdf",
        )

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        return IngestionResult(ok=False, error=f"Could not open PDF: {exc}")

    units: List[ExtractedUnit] = []
    for i, page in enumerate(doc, start=1):
        try:
            page_text = page.get_text().strip()
        except Exception:
            page_text = ""
        if page_text:
            units.append(ExtractedUnit(text=page_text, source=filename, page=i))

    if not units:
        return IngestionResult(
            ok=False,
            error=(
                "No extractable text found in this PDF. It may be a scanned/image-only "
                "PDF — OCR is not supported in this version."
            ),
        )

    return IngestionResult(ok=True, units=units)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def ingest_file(file_bytes: bytes, filename: str) -> IngestionResult:
    lower = (filename or "").lower()
    if lower.endswith(".txt"):
        return extract_from_txt(file_bytes, filename)
    if lower.endswith(".pdf"):
        return extract_from_pdf(file_bytes, filename)
    return IngestionResult(
        ok=False,
        error=f"Unsupported file type: {filename}. Please upload .txt or .pdf.",
    )