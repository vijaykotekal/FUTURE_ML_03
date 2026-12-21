"""Real-dataset sample loader for demonstrating HireSense AI with actual documents.

Never creates fake candidates, random scores, or hardcoded analytics.
Instead, it ingests real PDF resumes from the user's configured Kaggle dataset
folder and real job descriptions (stripping protected columns like `Preference`),
then runs the genuine NLP + TF-IDF + weighted scoring pipeline into SQLite.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from config.settings import KAGGLE_JOB_DESC_CSV, KAGGLE_RESUME_PDF_DIR
from database.models import Job, Resume
from modules.job_parser import create_job_from_parsed, parse_job_description, sample_kaggle_jobs
from services.resume_service import ingest_resume_bytes
from services.screening_service import run_screening_session


def load_real_dataset_examples(
    session: Session,
    actor_id: int | None = None,
    pdfs_per_category: int = 3,
) -> dict[str, Any]:
    """Ingest a compact real batch of Kaggle PDFs + jobs and run one screening session.

    Safe to call multiple times: duplicate PDFs are detected automatically by SHA-256.
    """
    summary: dict[str, Any] = {
        "resumes_ingested": 0,
        "resumes_skipped_dup": 0,
        "resumes_failed": 0,
        "jobs_created": 0,
        "sessions_run": 0,
        "errors": [],
    }

    # 1. Load real PDF resumes across 3 contrasting categories for realistic score spread
    if not KAGGLE_RESUME_PDF_DIR or not KAGGLE_RESUME_PDF_DIR.exists():
        summary["errors"].append(
            "Kaggle PDF directory not configured or missing (EXTERNAL_DATASET_ROOT/data/data)."
        )
    else:
        categories = ["INFORMATION-TECHNOLOGY", "ENGINEERING", "ACCOUNTANT"]
        for cat in categories:
            cat_dir = KAGGLE_RESUME_PDF_DIR / cat
            if not cat_dir.exists():
                continue
            for pdf_path in sorted(cat_dir.glob("*.pdf"))[:pdfs_per_category]:
                outcome = ingest_resume_bytes(
                    session=session,
                    filename=f"{cat}_{pdf_path.name}",
                    content=pdf_path.read_bytes(),
                    uploaded_by=actor_id,
                    source_category=cat,
                )
                if outcome.status == "success":
                    summary["resumes_ingested"] += 1
                elif outcome.status == "duplicate":
                    summary["resumes_skipped_dup"] += 1
                else:
                    summary["resumes_failed"] += 1

    # 2. Load real job descriptions (from Kaggle CSV if available, else realistic core tech JDs)
    existing_titles = {t.lower() for t in session.execute(select(Job.title)).scalars().all()}
    created_jobs: list[Job] = []

    if KAGGLE_JOB_DESC_CSV and KAGGLE_JOB_DESC_CSV.exists():
        for kw in ("Data Analyst", "Software Engineer"):
            samples = sample_kaggle_jobs(
                limit=1, keyword_filter=kw, chunk_size=1500, max_chunks=4
            )
            for item in samples:
                parsed = item["parsed"]
                if parsed.title.lower() not in existing_titles:
                    job = create_job_from_parsed(
                        session,
                        parsed,
                        department=item["department"],
                        created_by=actor_id,
                        source_dataset_id=item["source_dataset_id"],
                    )
                    created_jobs.append(job)
                    existing_titles.add(parsed.title.lower())
                    summary["jobs_created"] += 1

    # Also add one structured ML/Python role so IT resumes show clear skill matching & gaps
    ml_title = "Python & IT Systems Analyst"
    if ml_title.lower() not in existing_titles:
        ml_jd = (
            "Responsibilities\n"
            "Analyze enterprise IT systems, automate reporting pipelines, and support software deployments.\n"
            "Requirements\n"
            "Strong proficiency in SQL, Python, Linux, Networking, and Troubleshooting.\n"
            "Must have hands-on experience with Database Administration, Excel, and Communication.\n"
            "Minimum 2 years of experience. Bachelor's degree in Computer Science or IT required.\n"
            "Nice to Have\n"
            "Familiarity with AWS, Docker, Git, Power BI, and Project Management is a plus.\n"
        )
        ml_parsed = parse_job_description(ml_title, ml_jd)
        ml_job = create_job_from_parsed(
            session, ml_parsed, department="Information Technology", created_by=actor_id
        )
        created_jobs.append(ml_job)
        existing_titles.add(ml_title.lower())
        summary["jobs_created"] += 1

    # 3. Run genuine screening sessions if we have processed resumes and jobs
    processed_count = session.scalar(
        select(func.count(Resume.id)).where(
            Resume.extraction_status == "success", Resume.is_duplicate.is_(False)
        )
    ) or 0

    if processed_count > 0:
        target_jobs = created_jobs or list(session.execute(select(Job).limit(2)).scalars().all())
        for job in target_jobs[:2]:
            run_screening_session(
                session=session,
                job_id=job.id,
                created_by=actor_id,
                notes="Initial screening on real Kaggle dataset samples",
            )
            summary["sessions_run"] += 1

    return summary
