"""Unit & integration tests for Phase 3 resume parsing, validation, and deduplication."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import pytest
from docx import Document
from sqlalchemy.orm import sessionmaker

from config.settings import KAGGLE_RESUME_PDF_DIR
from database.db import create_db_engine, init_db
from database.repository import get_dashboard_metrics
from modules.duplicate_detector import find_near_duplicate_by_text
from modules.resume_parser import (
    extract_zip_resumes,
    parse_resume_bytes,
    parse_resume_file,
    sanitize_filename,
)
from services.resume_service import delete_resume, ingest_batch, ingest_resume_bytes


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a real valid multi-page text PDF in memory using PyMuPDF."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf_bytes() -> bytes:
    """Create a PDF containing only a blank raster image (no selectable text)."""
    doc = fitz.open()
    page = doc.new_page()
    # Embed a tiny solid 200x200 RGB image with no text layer
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 200), False)
    pix.clear_with(240)
    page.insert_image(fitz.Rect(50, 50, 350, 350), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    """Create a valid DOCX file in memory with paragraphs and optional layout table."""
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture()
def db_and_uploads(tmp_path: Path):
    eng = create_db_engine("sqlite:///:memory:")
    init_db(eng)
    SessionFactory = sessionmaker(bind=eng, autocommit=False, autoflush=False, expire_on_commit=False)
    session = SessionFactory()
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    try:
        yield session, uploads_dir
    finally:
        session.close()
        eng.dispose()


def test_sanitize_filename_blocks_traversal():
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename("..\\..\\secret\\cv.docx") == "cv.docx"
    assert "resume" in sanitize_filename("   ").lower()


def test_pdf_multipage_extraction_preserves_pages():
    pdf_bytes = _make_pdf_bytes([
        "Page One: Senior Python Developer with Scikit-learn and SQL experience.",
        "Page Two: Deployed Flask APIs on AWS using Docker containers.",
    ])
    result = parse_resume_bytes("alice_ml.pdf", pdf_bytes)
    assert result.extraction_status == "success"
    assert result.page_count == 2
    assert len(result.pages) == 2
    assert "Python" in result.pages[0].text
    assert "Docker" in result.pages[1].text
    assert result.is_scanned is False


def test_real_kaggle_pdf_extraction_if_available():
    if not KAGGLE_RESUME_PDF_DIR or not KAGGLE_RESUME_PDF_DIR.exists():
        pytest.skip("Kaggle PDF dataset directory not configured.")
    it_dir = KAGGLE_RESUME_PDF_DIR / "INFORMATION-TECHNOLOGY"
    sample_pdf = next(it_dir.glob("*.pdf"), None)
    if sample_pdf is None:
        pytest.skip("No sample PDF found in INFORMATION-TECHNOLOGY.")
    result = parse_resume_file(sample_pdf)
    assert result.extraction_status == "success"
    assert result.page_count >= 1
    assert len(result.raw_text) > 100


def test_txt_extraction_utf8_and_cp1252():
    text = "Software Engineer — built REST APIs in Python, C++, and Node.js."
    res_utf8 = parse_resume_bytes("dev.txt", text.encode("utf-8"))
    assert res_utf8.extraction_status == "success"
    assert "C++" in res_utf8.raw_text

    res_cp = parse_resume_bytes("dev_win.txt", text.encode("cp1252"))
    assert res_cp.extraction_status == "success"
    assert "Node.js" in res_cp.raw_text


def test_docx_extraction_reads_paragraphs_and_tables():
    docx_bytes = _make_docx_bytes(
        paragraphs=["Backend Developer skilled in Python and SQL."],
        table_rows=[["Languages", "Python, C#, TypeScript"], ["Cloud", "AWS, Docker"]],
    )
    res = parse_resume_bytes("bob.docx", docx_bytes)
    assert res.extraction_status == "success"
    assert "Backend Developer" in res.raw_text
    assert "AWS, Docker" in res.raw_text
    assert "C#" in res.raw_text


def test_invalid_and_empty_files_report_clear_errors():
    corrupt_pdf = parse_resume_bytes("fake.pdf", b"not actually a pdf file content")
    assert corrupt_pdf.extraction_status == "failed"
    assert "Invalid PDF" in corrupt_pdf.extraction_error

    empty_txt = parse_resume_bytes("blank.txt", b"   \n  ")
    assert empty_txt.extraction_status == "failed"
    assert "Empty" in empty_txt.extraction_error

    zero_bytes = parse_resume_bytes("zero.pdf", b"")
    assert zero_bytes.extraction_status == "failed"
    assert "0 bytes" in zero_bytes.extraction_error

    unsupported = parse_resume_bytes("photo.png", b"\x89PNG\r\n\x1a\n" + b"0" * 50)
    assert unsupported.extraction_status == "failed"
    assert "Unsupported" in unsupported.extraction_error

    oversized = parse_resume_bytes("huge.txt", b"A" * 200, max_size_bytes=100)
    assert oversized.extraction_status == "failed"
    assert "exceeds size limit" in oversized.extraction_error


def test_scanned_pdf_detected_cleanly():
    scanned = _make_scanned_pdf_bytes()
    res = parse_resume_bytes("scan.pdf", scanned)
    assert res.is_scanned is True
    # Unless Tesseract is installed on the machine, status must fail clearly with OCR hint
    if res.extraction_status == "failed":
        assert "Scanned PDF detected" in res.extraction_error


def test_zip_extraction_handles_valid_invalid_and_zip_slip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("good_cv.txt", "Python ML Engineer experienced with Scikit-learn, SQL, and Pandas.")
        zf.writestr("ignored.exe", "binary")
        zf.writestr("../../evil.txt", "Path traversal payload attempt.")
        zf.writestr("__MACOSX/._good_cv.txt", "meta")
    valid, errors = extract_zip_resumes("batch.zip", buf.getvalue())
    assert len(valid) == 1
    assert valid[0][0] == "good_cv.txt"
    assert len(errors) == 2
    assert any("unsupported" in e.extraction_error.lower() for e in errors)
    assert any("unsafe archive path" in e.extraction_error.lower() for e in errors)


def test_near_duplicate_content_detector():
    base_text = "Experienced Data Scientist skilled in Python SQL Pandas Scikit-learn Docker AWS Kubernetes."
    existing = [(1, "base.pdf", base_text)]
    near_copy = "Experienced Data Scientist skilled in Python SQL Pandas Scikit-learn Docker AWS Kubernetes!"
    different = "Experienced Accountant specializing in tax audits, payroll reconciliation, GAAP, and Excel."

    match = find_near_duplicate_by_text(near_copy, existing, threshold=0.90)
    assert match.is_duplicate is True
    assert match.matched_resume_id == 1

    no_match = find_near_duplicate_by_text(different, existing, threshold=0.90)
    assert no_match.is_duplicate is False


def test_resume_service_ingestion_duplicates_metrics_and_delete(db_and_uploads):
    session, uploads_dir = db_and_uploads
    pdf_bytes = _make_pdf_bytes(["Data Analyst with Python, SQL, Power BI, and Excel expertise."])
    same_text_txt = b"Data Analyst with Python, SQL, Power BI, and Excel expertise."

    out1 = ingest_resume_bytes(session, "cand1.pdf", pdf_bytes, uploads_dir=uploads_dir)
    assert out1.status == "success"
    assert out1.resume_id is not None

    # Exact SHA-256 duplicate
    out_exact = ingest_resume_bytes(session, "cand1_copy.pdf", pdf_bytes, uploads_dir=uploads_dir)
    assert out_exact.status == "duplicate"
    assert out_exact.duplicate_type == "exact_hash"

    # Near-duplicate (same content saved as TXT instead of PDF)
    out_near = ingest_resume_bytes(session, "cand1.txt", same_text_txt, uploads_dir=uploads_dir)
    assert out_near.status == "duplicate"
    assert out_near.duplicate_type == "content_similarity"

    # Batch with 1 valid DOCX + 1 bad file
    docx_bytes = _make_docx_bytes(["Cloud Engineer skilled in AWS, Terraform, Kubernetes, and Linux."])
    batch_outcomes = ingest_batch(
        session,
        [("cloud.docx", docx_bytes), ("broken.pdf", b"not pdf")],
        uploads_dir=uploads_dir,
    )
    assert {o.status for o in batch_outcomes} == {"success", "failed"}
    session.commit()

    metrics = get_dashboard_metrics(session)
    assert metrics["total_resumes"] == 5  # 2 success, 2 duplicate, 1 failed
    assert metrics["processed_resumes"] == 2
    assert metrics["duplicate_resumes"] == 2
    assert metrics["failed_resumes"] == 1

    # Delete removes DB row and disk file
    assert delete_resume(session, out1.resume_id) is True
    session.commit()
    assert len(list(uploads_dir.iterdir())) == 1
