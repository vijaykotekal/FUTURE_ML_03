"""Unit & integration tests for Phase 7 ranking, filtering, roadmap, exports & screening."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy.orm import sessionmaker

from database.db import create_db_engine, init_db
from modules.job_parser import create_job_from_parsed, parse_job_description
from modules.ranking_engine import (
    RankedCandidate,
    export_rankings_csv,
    export_rankings_excel,
    filter_rankings,
    generate_skill_gap_roadmap,
    rank_candidates,
    sort_rankings,
)
from services.resume_service import ingest_resume_bytes
from services.screening_service import (
    evaluate_candidate_across_jobs,
    get_session_rankings,
    run_screening_session,
)


def _sample_ranked() -> list[RankedCandidate]:
    return [
        RankedCandidate(
            rank=0, candidate_id=1, candidate_code="CND-AAA", display_name="Zoe",
            resume_id=1, resume_filename="zoe.pdf", final_score=75.0, skill_score=70.0,
            similarity_score=80.0, experience_score=100.0, education_score=100.0,
            experience_available=True, education_available=True,
            mandatory_coverage_pct=50.0, preferred_coverage_pct=100.0,
            matched_mandatory=["Python"], missing_mandatory=["Docker"],
            matched_preferred=["AWS"], additional_skills=["Git"],
            experience_years=3.0, highest_degree="B.Tech", screening_status="Shortlisted",
        ),
        RankedCandidate(
            rank=0, candidate_id=2, candidate_code="CND-BBB", display_name="Aaron",
            resume_id=2, resume_filename="aaron.pdf", final_score=75.0, skill_score=85.0,
            similarity_score=65.0, experience_score=None, education_score=None,
            experience_available=False, education_available=False,
            mandatory_coverage_pct=100.0, preferred_coverage_pct=50.0,
            matched_mandatory=["Python", "Docker"], missing_mandatory=[],
            matched_preferred=[], additional_skills=["SQL"],
            experience_years=None, highest_degree=None, screening_status="New",
        ),
    ]


def test_deterministic_tie_breaking_ignores_name():
    ranked = rank_candidates(_sample_ranked())
    # Both have 75.0 final_score, but CND-BBB has 100% mandatory coverage > 50%
    assert ranked[0].candidate_code == "CND-BBB"
    assert ranked[0].rank == 1
    assert ranked[1].rank == 2


def test_filters_and_sorting():
    ranked = rank_candidates(_sample_ranked())
    assert len(filter_rankings(ranked, required_skills=["Docker"])) == 1
    assert len(filter_rankings(ranked, min_experience=2.0)) == 1
    assert len(filter_rankings(ranked, education_query="B.Tech")) == 1
    assert len(filter_rankings(ranked, statuses=["Shortlisted"])) == 1
    assert len(filter_rankings(ranked, search_query="sql")) == 1

    sorted_by_exp = sort_rankings(ranked, "experience_years", ascending=False)
    assert sorted_by_exp[0].candidate_code == "CND-AAA"
    assert sorted_by_exp[-1].experience_years is None  # None placed last


def test_skill_gap_roadmap_prioritizes_mandatory_and_includes_disclaimer():
    roadmap = generate_skill_gap_roadmap(
        matched_mandatory=["Python"],
        missing_mandatory=["Docker"],
        missing_preferred=["AWS"],
        additional_skills=["Git"],
    )
    assert len(roadmap["roadmap_steps"]) == 2
    assert roadmap["roadmap_steps"][0]["skill"] == "Docker"
    assert "High" in roadmap["roadmap_steps"][0]["priority"]
    assert roadmap["roadmap_steps"][1]["skill"] == "AWS"
    assert "informational" in roadmap["disclaimer"].lower()


def test_csv_and_excel_exports_parse_cleanly():
    ranked = rank_candidates(_sample_ranked())
    csv_bytes = export_rankings_csv(ranked)
    df_csv = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(df_csv) == 2
    assert "Final Score (%)" in df_csv.columns

    xlsx_bytes = export_rankings_excel(ranked)
    df_xlsx = pd.read_excel(io.BytesIO(xlsx_bytes))
    assert len(df_xlsx) == 2
    assert df_xlsx.iloc[0]["Candidate Code"] == "CND-BBB"


def test_end_to_end_screening_session_reproducibility_and_multi_job(tmp_path: Path):
    eng = create_db_engine("sqlite:///:memory:")
    init_db(eng)
    SessionFactory = sessionmaker(bind=eng, autocommit=False, autoflush=False, expire_on_commit=False)
    session = SessionFactory()
    uploads = tmp_path / "uploads"
    uploads.mkdir()

    try:
        # Ingest 2 real resumes
        ml_cv = (
            "Ananya Rao\nananya@example.com\n"
            "Summary\nML Engineer with 3+ years of experience.\n"
            "Education\nB.Tech in Computer Science\n"
            "Projects\nBuilt NLP models using Python, Scikit-learn, Pandas, SQL, and Docker.\n"
        ).encode("utf-8")
        acct_cv = (
            "Rohan Verma\nrohan@example.com\n"
            "Summary\nAccountant with 4+ years of experience in Auditing, Taxation, GAAP, and Excel.\n"
            "Education\nB.Com\n"
        ).encode("utf-8")

        out_ml = ingest_resume_bytes(session, "ananya.txt", ml_cv, uploads_dir=uploads)
        out_ac = ingest_resume_bytes(session, "rohan.txt", acct_cv, uploads_dir=uploads)

        # Create 2 distinct jobs
        ml_job = create_job_from_parsed(
            session,
            parse_job_description(
                "ML Engineer",
                "Requirements: Python, Scikit-learn, SQL. Nice to have: Docker, AWS. 2+ years experience. B.Tech preferred.",
            ),
        )
        fin_job = create_job_from_parsed(
            session,
            parse_job_description(
                "Senior Accountant",
                "Requirements: Accounting, Auditing, Taxation, GAAP, Excel. 3+ years experience.",
            ),
        )
        session.commit()

        # Run screening on ML Engineer job
        scr_session, live_ranked = run_screening_session(session, ml_job.id)
        session.commit()

        assert len(live_ranked) == 2
        assert live_ranked[0].candidate_id == out_ml.candidate_id
        assert live_ranked[0].final_score > live_ranked[1].final_score

        # Reproducibility: reading back from DB matches live run exactly
        reloaded = get_session_rankings(session, scr_session.id)
        assert [r.final_score for r in reloaded] == [r.final_score for r in live_ranked]
        assert [r.candidate_id for r in reloaded] == [r.candidate_id for r in live_ranked]

        # Multi-job intelligence: Ananya scores higher for ML Engineer than Accountant
        multi = evaluate_candidate_across_jobs(session, out_ml.candidate_id)
        assert len(multi) == 2
        assert multi[0]["job_id"] == ml_job.id
        assert multi[0]["final_score"] > multi[1]["final_score"]
        assert out_ac.candidate_id is not None
    finally:
        session.close()
        eng.dispose()
