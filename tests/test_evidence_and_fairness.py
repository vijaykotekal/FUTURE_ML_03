"""Unit tests for Phase 8 evidence traceability, ambiguity detector & fairness audit."""

from __future__ import annotations

from modules.evidence_extractor import build_requirement_evidence, detect_resume_uncertainties
from modules.fairness_audit import (
    TRANSPARENT_LIMITATIONS,
    audit_job_and_criteria,
    detect_ignored_sensitive_fields_in_resume,
)


def test_evidence_traceability_returns_sentence_and_flags_missing():
    cand_skills = [
        {
            "skill_name": "Python",
            "evidence_sentence": "Developed an NLP classifier using Python and Scikit-learn.",
            "page_number": 2,
            "mention_count": 3,
            "verification_status": "Verified from resume text",
            "confidence": 0.95,
        }
    ]
    records = build_requirement_evidence(
        matched_skills=["Python", "SQL"],
        candidate_skills=cand_skills,
        requirement_types={"Python": "mandatory", "SQL": "preferred"},
    )
    assert len(records) == 2
    assert records[0].skill_name == "Python"
    assert records[0].page_number == 2
    assert "NLP classifier" in records[0].evidence_sentence
    assert records[0].verification_status == "Verified from resume text"

    # Missing evidence record must flag manual verification, never invent a quote
    assert records[1].skill_name == "SQL"
    assert records[1].evidence_sentence is None
    assert records[1].verification_status == "Requires manual verification"


def test_ambiguity_detector_flags_conflicts_without_accusations():
    raw_text = (
        "Skills: Docker\n"
        "Experience\n"
        "Data Analyst (2024 - 2021)\n"
        "Certifications\n"
        "AWS Certified\n"
    )
    profile = {
        "years_of_experience": {"value": None, "status": "Information unavailable"},
        "certifications": ["AWS Certified"],
        "email": {"value": None},
        "highest_degree": {"value": None},
        "university": {"value": None},
    }
    cand_skills = [
        {
            "skill_name": "Docker",
            "mention_count": 1,
            "verification_status": "Requires manual verification",
            "evidence_sentence": "Skills: Docker",
        }
    ]
    flags = detect_resume_uncertainties(raw_text, profile, cand_skills, ["Short JD warning"])
    categories = {f.category for f in flags}
    assert "Single-Mention Skill" in categories
    assert "Experience Duration" in categories
    assert "Date Range Conflict" in categories
    assert "Certification Detail" in categories
    assert "Job Requirement Ambiguity" in categories

    # Ensure tone is respectful and never accuses candidate of dishonesty
    all_text = " ".join(f.detail.lower() for f in flags)
    assert "fake" not in all_text
    assert "lying" not in all_text
    assert "fraud" not in all_text


def test_fairness_audit_flags_biased_jd_clauses_and_states_limitations():
    report = audit_job_and_criteria(
        job_title="Sales Executive",
        job_description="Young and energetic male only candidate, unmarried, photograph required.",
        mandatory_skills=["Communication", "Sales"],
        preferred_skills=["CRM"],
        scoring_weights={"skills": 50, "similarity": 30, "experience": 10, "education": 10},
        stripped_dataset_columns=["Preference"],
    )
    flagged_cats = {c["category"] for c in report.flagged_jd_clauses}
    assert "Gender / Sex" in flagged_cats
    assert "Age" in flagged_cats
    assert "Marital Status" in flagged_cats
    assert "Religion / Caste / Race" in flagged_cats
    assert "preference" in report.excluded_attributes
    assert "Preference" in report.stripped_dataset_columns
    assert len(report.limitations) == len(TRANSPARENT_LIMITATIONS)
    assert any("does not guarantee" in lim.lower() for lim in report.limitations)


def test_detect_ignored_sensitive_fields_in_resume():
    text = "Gender: Male\nDate of Birth: 01/01/2000\nMarital Status: Single\nPython Developer"
    found = detect_ignored_sensitive_fields_in_resume(text)
    assert "Gender" in found
    assert "Date of Birth / Age" in found
    assert "Marital Status" in found
