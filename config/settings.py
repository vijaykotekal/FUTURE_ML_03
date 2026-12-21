"""Central application settings for HireSense AI."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root: .../HireSense-AI
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load .env if present (never raises if missing)
load_dotenv(PROJECT_ROOT / ".env")

APP_NAME: str = os.getenv("APP_NAME", "HireSense AI")
APP_TAGLINE: str = "Intelligent Resume Screening & Candidate Intelligence Platform"
APP_VERSION: str = "0.2.0"
ALGORITHM_VERSION: str = "tfidf-weighted-v1.0"
APP_ENV: str = os.getenv("APP_ENV", "development")

# Core storage directories
DATA_DIR: Path = PROJECT_ROOT / "data"
DATASETS_DIR: Path = DATA_DIR / "datasets"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
PROCESSED_DIR: Path = DATA_DIR / "processed"
BACKUPS_DIR: Path = DATA_DIR / "backups"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"

# Ensure required runtime directories exist
for _directory in (DATA_DIR, DATASETS_DIR, UPLOADS_DIR, PROCESSED_DIR, BACKUPS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# SQLite database path
_raw_db_path = os.getenv("DATABASE_PATH", "data/hiresense.db")
DATABASE_PATH: Path = (
    Path(_raw_db_path) if Path(_raw_db_path).is_absolute() else PROJECT_ROOT / _raw_db_path
)
DATABASE_URL: str = f"sqlite:///{DATABASE_PATH.as_posix()}"

# Dataset paths: prefer project-local data/datasets/, fall back to EXTERNAL_DATASET_ROOT
_ext_root = os.getenv("EXTERNAL_DATASET_ROOT", "").strip()
EXTERNAL_DATASET_ROOT: Path | None = Path(_ext_root) if _ext_root else None


def _resolve_dataset_path(local_rel: str, external_rel: str) -> Path | None:
    local_candidate = DATASETS_DIR / local_rel
    if local_candidate.exists():
        return local_candidate
    if EXTERNAL_DATASET_ROOT:
        ext_candidate = EXTERNAL_DATASET_ROOT / external_rel
        if ext_candidate.exists():
            return ext_candidate
    return local_candidate


KAGGLE_RESUME_CSV: Path | None = _resolve_dataset_path(
    "Resume/Resume.csv", "Resume/Resume.csv"
)
KAGGLE_RESUME_PDF_DIR: Path | None = _resolve_dataset_path(
    "resume_pdfs", "data/data"
)
KAGGLE_JOB_DESC_CSV: Path | None = _resolve_dataset_path(
    "job_descriptions.csv", "job_descriptions.csv"
)
ONET_EXCEL_DIR: Path | None = _resolve_dataset_path(
    "db_31_1_excel", "db_31_1_excel"
)

# Upload validation constraints
ALLOWED_RESUME_EXTENSIONS: set[str] = {".pdf", ".txt", ".docx"}
ALLOWED_ARCHIVE_EXTENSIONS: set[str] = {".zip"}
MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MAX_ZIP_FILES: int = int(os.getenv("MAX_ZIP_FILES", "100"))
MAX_ZIP_UNCOMPRESSED_BYTES: int = 100 * 1024 * 1024  # 100 MB zip-bomb guard

# Optional OCR path
TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "").strip()

# Candidate workflow statuses (human decision support — never auto-hired/rejected)
CANDIDATE_STATUSES: tuple[str, ...] = (
    "New",
    "Under Review",
    "Shortlisted",
    "Interview Scheduled",
    "On Hold",
    "Not Selected",
)

# User roles
USER_ROLES: tuple[str, ...] = ("admin", "recruiter")

# Verification labels (used in evidence & ambiguity modules)
VERIFICATION_LABELS: tuple[str, ...] = (
    "Verified from resume text",
    "Requires manual verification",
    "Information unavailable",
    "Extraction uncertain",
)

# Protected / sensitive attributes strictly excluded from ranking signals
PROTECTED_ATTRIBUTES: tuple[str, ...] = (
    "name",
    "email",
    "phone",
    "address",
    "photograph",
    "gender",
    "sex",
    "religion",
    "caste",
    "race",
    "ethnicity",
    "age",
    "date_of_birth",
    "marital_status",
    "nationality",
    "disability",
    "preference",  # Present in Kaggle job_descriptions.csv (e.g. Male/Female/Both)
)
