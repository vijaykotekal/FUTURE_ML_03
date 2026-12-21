"""Resume document validation and text extraction for PDF, DOCX, TXT, and ZIP.

Preserves page numbers wherever possible so downstream explainability and
evidence traceability modules can cite the exact source page.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import pymupdf as fitz  # PyMuPDF
import pdfplumber
from docx import Document

from config.settings import (
    ALLOWED_ARCHIVE_EXTENSIONS,
    ALLOWED_RESUME_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_ZIP_FILES,
    MAX_ZIP_UNCOMPRESSED_BYTES,
    TESSERACT_CMD,
)

# Minimum characters expected before classifying a document as empty/unreadable
MIN_TEXT_LENGTH = 20
# Below this average chars/page on a multi-page or single-page PDF with images, treat as scanned
SCANNED_CHARS_PER_PAGE_THRESHOLD = 40


@dataclass
class PageContent:
    """Extracted text belonging to a single document page (1-indexed)."""

    page_number: int
    text: str


@dataclass
class ExtractionResult:
    """Structured output returned for every uploaded resume (success or failure)."""

    original_filename: str
    file_type: str
    file_size_bytes: int
    sha256_hash: str
    extraction_status: str  # 'success' | 'failed'
    page_count: int = 0
    raw_text: str = ""
    pages: list[PageContent] = field(default_factory=list)
    extraction_method: str | None = None
    extraction_error: str | None = None
    is_scanned: bool = False
    warnings: list[str] = field(default_factory=list)

    def pages_to_json(self) -> str:
        """Serialize per-page text for database storage."""
        return json.dumps([asdict(p) for p in self.pages], ensure_ascii=False)


def compute_sha256(content: bytes) -> str:
    """Compute hex SHA-256 hash of raw file bytes for exact duplicate detection."""
    return hashlib.sha256(content).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal paths and unsafe characters from an uploaded filename."""
    # Handle both Windows backslashes and POSIX forward slashes
    base = filename.replace("\\", "/").split("/")[-1].strip()
    # Replace anything outside safe ASCII word chars, dots, hyphens, spaces
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip(" ._")
    return cleaned or "unnamed_resume"


def _tesseract_available() -> tuple[bool, str | None]:
    """Check whether pytesseract and the Tesseract binary are available."""
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False, None

    if TESSERACT_CMD and Path(TESSERACT_CMD).exists():
        return True, TESSERACT_CMD

    found = shutil.which("tesseract")
    if found:
        return True, found

    return False, None


def _run_ocr_on_pdf(content: bytes) -> tuple[list[PageContent], str | None]:
    """Attempt OCR extraction on a scanned PDF if Tesseract is installed."""
    available, cmd_path = _tesseract_available()
    if not available or not cmd_path:
        return [], None

    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = cmd_path
    pages: list[PageContent] = []
    doc = fitz.open(stream=content, filetype="pdf")
    try:
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img) or ""
            pages.append(PageContent(page_number=idx, text=text.strip()))
    finally:
        doc.close()
    return pages, "ocr_tesseract"


def _extract_pdf_pymupdf(content: bytes) -> tuple[list[PageContent], int, bool]:
    """Extract PDF text page-by-page using PyMuPDF and check for embedded images."""
    doc = fitz.open(stream=content, filetype="pdf")
    pages: list[PageContent] = []
    has_images = False
    try:
        page_count = doc.page_count
        for idx, page in enumerate(doc, start=1):
            if page.get_images(full=False):
                has_images = True
            text = page.get_text("text") or ""
            pages.append(PageContent(page_number=idx, text=text.strip()))
    finally:
        doc.close()
    return pages, page_count, has_images


def _extract_pdf_pdfplumber(content: bytes) -> tuple[list[PageContent], int]:
    """Fallback PDF extraction using pdfplumber when PyMuPDF fails or yields little text."""
    pages: list[PageContent] = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        page_count = len(pdf.pages)
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append(PageContent(page_number=idx, text=text.strip()))
    return pages, page_count


def _extract_pdf(filename: str, content: bytes, sha256: str) -> ExtractionResult:
    """Validate and extract text from a PDF resume with fallback and scanned-PDF detection."""
    if not content.lstrip().startswith(b"%PDF-"):
        return ExtractionResult(
            original_filename=filename,
            file_type=".pdf",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            extraction_error="Invalid PDF file: missing '%PDF-' header. The file may be corrupt or renamed.",
        )

    pages: list[PageContent] = []
    page_count = 0
    has_images = False
    method = "pymupdf"
    warnings: list[str] = []

    try:
        pages, page_count, has_images = _extract_pdf_pymupdf(content)
    except Exception as exc:
        warnings.append(f"PyMuPDF extraction failed ({exc}); attempted pdfplumber fallback.")
        try:
            pages, page_count = _extract_pdf_pdfplumber(content)
            method = "pdfplumber"
        except Exception as fallback_exc:
            return ExtractionResult(
                original_filename=filename,
                file_type=".pdf",
                file_size_bytes=len(content),
                sha256_hash=sha256,
                extraction_status="failed",
                extraction_error=f"Corrupt or unreadable PDF file: {fallback_exc}",
                warnings=warnings,
            )

    if page_count == 0:
        return ExtractionResult(
            original_filename=filename,
            file_type=".pdf",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            extraction_error="Empty PDF document: contains 0 pages.",
            warnings=warnings,
        )

    raw_text = "\n\n".join(p.text for p in pages if p.text).strip()

    # Try pdfplumber fallback if PyMuPDF extracted very little text
    if len(raw_text) < MIN_TEXT_LENGTH and method == "pymupdf":
        try:
            alt_pages, alt_count = _extract_pdf_pdfplumber(content)
            alt_text = "\n\n".join(p.text for p in alt_pages if p.text).strip()
            if len(alt_text) > len(raw_text):
                pages, page_count, raw_text = alt_pages, alt_count, alt_text
                method = "pdfplumber"
        except Exception as exc:
            warnings.append(f"pdfplumber fallback skipped: {exc}")

    avg_chars = len(raw_text) / max(page_count, 1)
    looks_scanned = (avg_chars < SCANNED_CHARS_PER_PAGE_THRESHOLD and has_images) or (
        len(raw_text) < MIN_TEXT_LENGTH and has_images
    )

    if looks_scanned:
        try:
            ocr_pages, ocr_method = _run_ocr_on_pdf(content)
            ocr_text = "\n\n".join(p.text for p in ocr_pages if p.text).strip()
            if ocr_method and len(ocr_text) >= MIN_TEXT_LENGTH:
                return ExtractionResult(
                    original_filename=filename,
                    file_type=".pdf",
                    file_size_bytes=len(content),
                    sha256_hash=sha256,
                    extraction_status="success",
                    page_count=page_count,
                    raw_text=ocr_text,
                    pages=ocr_pages,
                    extraction_method=ocr_method,
                    is_scanned=True,
                    warnings=warnings + ["Text extracted via Tesseract OCR; verify carefully."],
                )
        except Exception as ocr_exc:
            warnings.append(f"OCR attempt failed: {ocr_exc}")

        return ExtractionResult(
            original_filename=filename,
            file_type=".pdf",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            page_count=page_count,
            raw_text=raw_text,
            pages=pages,
            extraction_method=method,
            is_scanned=True,
            extraction_error=(
                "Scanned PDF detected (image-based document with minimal selectable text). "
                "OCR is unavailable — install Tesseract OCR or upload a text-based PDF/DOCX."
            ),
            warnings=warnings,
        )

    if len(raw_text) < MIN_TEXT_LENGTH:
        return ExtractionResult(
            original_filename=filename,
            file_type=".pdf",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            page_count=page_count,
            raw_text=raw_text,
            pages=pages,
            extraction_method=method,
            extraction_error=(
                f"Empty or unreadable PDF document: extracted only {len(raw_text)} characters."
            ),
            warnings=warnings,
        )

    return ExtractionResult(
        original_filename=filename,
        file_type=".pdf",
        file_size_bytes=len(content),
        sha256_hash=sha256,
        extraction_status="success",
        page_count=page_count,
        raw_text=raw_text,
        pages=pages,
        extraction_method=method,
        is_scanned=False,
        warnings=warnings,
    )


def _extract_docx(filename: str, content: bytes, sha256: str) -> ExtractionResult:
    """Extract text from paragraphs and layout tables inside a DOCX resume."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            if "word/document.xml" not in zf.namelist():
                return ExtractionResult(
                    original_filename=filename,
                    file_type=".docx",
                    file_size_bytes=len(content),
                    sha256_hash=sha256,
                    extraction_status="failed",
                    extraction_error="Invalid DOCX file: missing word/document.xml structure.",
                )
    except zipfile.BadZipFile:
        return ExtractionResult(
            original_filename=filename,
            file_type=".docx",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            extraction_error="Corrupt or invalid DOCX file (not a valid ZIP archive).",
        )

    try:
        doc = Document(io.BytesIO(content))
        parts: list[str] = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)

        # Many modern resumes place skills/experience inside borderless tables
        for table in doc.tables:
            for row in table.rows:
                row_cells = []
                seen_in_row: set[str] = set()
                for cell in row.cells:
                    ct = cell.text.strip()
                    if ct and ct not in seen_in_row:
                        row_cells.append(ct)
                        seen_in_row.add(ct)
                if row_cells:
                    parts.append(" | ".join(row_cells))

        raw_text = "\n".join(parts).strip()
    except Exception as exc:
        return ExtractionResult(
            original_filename=filename,
            file_type=".docx",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            extraction_error=f"Failed to read DOCX document: {exc}",
        )

    if len(raw_text) < MIN_TEXT_LENGTH:
        return ExtractionResult(
            original_filename=filename,
            file_type=".docx",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            page_count=1,
            raw_text=raw_text,
            extraction_method="python-docx",
            extraction_error=(
                f"Empty DOCX document: extracted only {len(raw_text)} characters."
            ),
        )

    return ExtractionResult(
        original_filename=filename,
        file_type=".docx",
        file_size_bytes=len(content),
        sha256_hash=sha256,
        extraction_status="success",
        page_count=1,
        raw_text=raw_text,
        pages=[PageContent(page_number=1, text=raw_text)],
        extraction_method="python-docx",
    )


def _extract_txt(filename: str, content: bytes, sha256: str) -> ExtractionResult:
    """Decode a plain-text resume using safe multi-encoding fallbacks."""
    decoded: str | None = None
    used_encoding = "utf-8"
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = content.decode(enc)
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        return ExtractionResult(
            original_filename=filename,
            file_type=".txt",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            extraction_error="Could not decode TXT file encoding.",
        )

    raw_text = decoded.strip()
    if len(raw_text) < MIN_TEXT_LENGTH:
        return ExtractionResult(
            original_filename=filename,
            file_type=".txt",
            file_size_bytes=len(content),
            sha256_hash=sha256,
            extraction_status="failed",
            page_count=1,
            raw_text=raw_text,
            extraction_method=f"text-{used_encoding}",
            extraction_error=(
                f"Empty or too-short TXT resume: only {len(raw_text)} characters found."
            ),
        )

    return ExtractionResult(
        original_filename=filename,
        file_type=".txt",
        file_size_bytes=len(content),
        sha256_hash=sha256,
        extraction_status="success",
        page_count=1,
        raw_text=raw_text,
        pages=[PageContent(page_number=1, text=raw_text)],
        extraction_method=f"text-{used_encoding}",
    )


def parse_resume_bytes(
    filename: str,
    content: bytes,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> ExtractionResult:
    """Validate and parse a single uploaded resume (PDF, DOCX, or TXT)."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    size = len(content)
    sha256 = compute_sha256(content)

    if ext not in ALLOWED_RESUME_EXTENSIONS:
        return ExtractionResult(
            original_filename=safe_name,
            file_type=ext or "unknown",
            file_size_bytes=size,
            sha256_hash=sha256,
            extraction_status="failed",
            extraction_error=(
                f"Unsupported file type '{ext or 'none'}'. Allowed formats: PDF, DOCX, TXT."
            ),
        )

    if size == 0:
        return ExtractionResult(
            original_filename=safe_name,
            file_type=ext,
            file_size_bytes=0,
            sha256_hash=sha256,
            extraction_status="failed",
            extraction_error="Empty file (0 bytes uploaded).",
        )

    if size > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = size / (1024 * 1024)
        return ExtractionResult(
            original_filename=safe_name,
            file_type=ext,
            file_size_bytes=size,
            sha256_hash=sha256,
            extraction_status="failed",
            extraction_error=(
                f"File exceeds size limit ({actual_mb:.2f} MB > {limit_mb:.0f} MB)."
            ),
        )

    if ext == ".pdf":
        return _extract_pdf(safe_name, content, sha256)
    if ext == ".docx":
        return _extract_docx(safe_name, content, sha256)
    return _extract_txt(safe_name, content, sha256)


def parse_resume_file(path: Path) -> ExtractionResult:
    """Read a local resume file from disk and parse it."""
    if not path.exists() or not path.is_file():
        return ExtractionResult(
            original_filename=sanitize_filename(path.name),
            file_type=path.suffix.lower() or "unknown",
            file_size_bytes=0,
            sha256_hash="",
            extraction_status="failed",
            extraction_error=f"File not found: {path.name}",
        )
    return parse_resume_bytes(path.name, path.read_bytes())


def extract_zip_resumes(
    zip_filename: str,
    zip_bytes: bytes,
    max_files: int = MAX_ZIP_FILES,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
) -> tuple[list[tuple[str, bytes]], list[ExtractionResult]]:
    """Safely extract supported resumes from a ZIP archive with zip-slip/bomb guards.

    Returns:
        (valid_entries, error_results)
        - valid_entries: list of (sanitized_filename, raw_bytes) ready for ingestion
        - error_results: ExtractionResult objects explaining skipped/invalid items
    """
    valid_entries: list[tuple[str, bytes]] = []
    errors: list[ExtractionResult] = []
    safe_zip_name = sanitize_filename(zip_filename)

    if Path(safe_zip_name).suffix.lower() not in ALLOWED_ARCHIVE_EXTENSIONS:
        errors.append(
            ExtractionResult(
                original_filename=safe_zip_name,
                file_type=Path(safe_zip_name).suffix.lower(),
                file_size_bytes=len(zip_bytes),
                sha256_hash=compute_sha256(zip_bytes),
                extraction_status="failed",
                extraction_error="Invalid archive extension; expected .zip.",
            )
        )
        return valid_entries, errors

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile:
        errors.append(
            ExtractionResult(
                original_filename=safe_zip_name,
                file_type=".zip",
                file_size_bytes=len(zip_bytes),
                sha256_hash=compute_sha256(zip_bytes),
                extraction_status="failed",
                extraction_error="Corrupt or unreadable ZIP archive.",
            )
        )
        return valid_entries, errors

    total_uncompressed = 0
    processed_count = 0

    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue

            member_path = PurePosixPath(info.filename.replace("\\", "/"))
            # Skip macOS metadata artifacts
            if "__MACOSX" in member_path.parts or member_path.name.startswith("._"):
                continue

            # Guard against zip-slip path traversal
            if ".." in member_path.parts or member_path.is_absolute():
                errors.append(
                    ExtractionResult(
                        original_filename=sanitize_filename(member_path.name),
                        file_type=member_path.suffix.lower() or "unknown",
                        file_size_bytes=info.file_size,
                        sha256_hash="",
                        extraction_status="failed",
                        extraction_error=f"Blocked unsafe archive path in {safe_zip_name}: {info.filename}",
                    )
                )
                continue

            processed_count += 1
            if processed_count > max_files:
                errors.append(
                    ExtractionResult(
                        original_filename=safe_zip_name,
                        file_type=".zip",
                        file_size_bytes=len(zip_bytes),
                        sha256_hash="",
                        extraction_status="failed",
                        extraction_error=f"ZIP exceeds maximum allowed file count ({max_files}). Remaining files skipped.",
                    )
                )
                break

            total_uncompressed += info.file_size
            if total_uncompressed > max_uncompressed_bytes:
                errors.append(
                    ExtractionResult(
                        original_filename=safe_zip_name,
                        file_type=".zip",
                        file_size_bytes=len(zip_bytes),
                        sha256_hash="",
                        extraction_status="failed",
                        extraction_error="ZIP exceeds maximum allowed uncompressed size limit (100 MB). Extraction stopped.",
                    )
                )
                break

            clean_name = sanitize_filename(member_path.name)
            ext = Path(clean_name).suffix.lower()
            if ext not in ALLOWED_RESUME_EXTENSIONS:
                errors.append(
                    ExtractionResult(
                        original_filename=clean_name,
                        file_type=ext or "unknown",
                        file_size_bytes=info.file_size,
                        sha256_hash="",
                        extraction_status="failed",
                        extraction_error=(
                            f"Skipped unsupported file inside ZIP: '{clean_name}' (allowed: PDF, DOCX, TXT)."
                        ),
                    )
                )
                continue

            try:
                raw_bytes = zf.read(info)
                valid_entries.append((clean_name, raw_bytes))
            except Exception as exc:
                errors.append(
                    ExtractionResult(
                        original_filename=clean_name,
                        file_type=ext,
                        file_size_bytes=info.file_size,
                        sha256_hash="",
                        extraction_status="failed",
                        extraction_error=f"Failed to read '{clean_name}' from ZIP: {exc}",
                    )
                )

    return valid_entries, errors
