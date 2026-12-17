from __future__ import annotations

import io

import pymupdf

from src.rag import _extract_pdf_pages, _split_text


def make_test_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Cloud Cost Policy\nIdle resources should be reviewed monthly.")
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def test_extract_pdf_pages_preserves_page_number() -> None:
    pages = _extract_pdf_pages(make_test_pdf())
    assert len(pages) == 1
    assert pages[0][0] == 1
    assert "Idle resources" in pages[0][1]


def test_split_text_creates_overlapping_chunks() -> None:
    source = "word " * 500
    chunks = _split_text(source, chunk_size=500, overlap=100)
    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)
    assert len(chunks[0]) <= 500
