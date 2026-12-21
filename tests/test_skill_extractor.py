"""Unit tests for Phase 4 NLP preprocessing, skill extraction, and field parsing."""

from __future__ import annotations

import pandas as pd
import pytest

from config.settings import KAGGLE_RESUME_CSV, ONET_EXCEL_DIR
from modules.skill_extractor import (
    extract_resume_profile,
    extract_skills,
    load_onet_hot_technologies,
)
from modules.text_preprocessing import preprocess_text


def test_preprocess_preserves_technical_terms():
    raw = "Built APIs with C++, C#, .NET, Node.js, AWS, CI/CD, and Scikit-learn!"
    processed = preprocess_text(raw)
    assert "c_plus_plus" in processed
    assert "c_sharp" in processed
    assert "dotnet" in processed
    assert "nodejs" in processed
    assert "aws" in processed
    assert "cicd" in processed
    assert "scikitlearn" in processed


def test_preprocess_strips_emails_and_phones():
    raw = "Contact john.doe@example.com or +91 98765 43210 for Python roles."
    processed = preprocess_text(raw)
    assert "example" not in processed
    assert "98765" not in processed
    assert "python" in processed


def test_skill_extraction_handles_special_tech_and_aliases():
    text = (
        "Skills: C++, C#, .NET, Node.js, sklearn, postgres, k8s, AWS, Docker.\n"
        "I want to go to a great team and learn new things."
    )
    skills = extract_skills(text)
    names = {s.skill_name for s in skills}
    assert {"C++", "C#", ".NET", "Node.js", "Scikit-learn", "PostgreSQL", "Kubernetes", "AWS", "Docker"}.issubset(names)
    # Ordinary English word "go" must NOT be flagged as Go language
    assert "Go" not in names


def test_evidence_sentence_page_and_verification_labels():
    pages = [
        (1, "Skills\nDocker"),
        (2, "Projects\nDeveloped a machine learning application using Python and Scikit-learn."),
    ]
    raw = "\n".join(t for _, t in pages)
    skills = {s.skill_name: s for s in extract_skills(raw, pages=pages)}

    # Docker mentioned only once in bare Skills list -> manual verification
    assert skills["Docker"].verification_status == "Requires manual verification"
    assert skills["Docker"].page_number == 1

    # Python mentioned inside project action sentence -> verified from resume text
    assert skills["Python"].verification_status == "Verified from resume text"
    assert skills["Python"].page_number == 2
    assert "Scikit-learn" in skills["Python"].evidence_sentence


def test_resume_profile_extracts_real_fields_and_does_not_fabricate():
    text = (
        "Priya Sharma\n"
        "priya.sharma@example.com | +91 9876543210\n"
        "Summary\n"
        "Machine Learning Engineer with 3+ years of experience building NLP pipelines.\n"
        "Education\n"
        "B.Tech in Computer Science, Jawaharlal Nehru Technological University\n"
        "Experience\n"
        "Software Engineer Intern at TechCorp (2022 - 2023)\n"
        "Built REST APIs using Python, FastAPI, PostgreSQL, and Docker.\n"
        "Projects\n"
        "HireSense NLP Screener using Python and Scikit-learn.\n"
        "Certifications\n"
        "AWS Certified Cloud Practitioner\n"
    )
    profile = extract_resume_profile(text, pages=[(1, text)])
    assert profile.candidate_name.value == "Priya Sharma"
    assert profile.email.value == "priya.sharma@example.com"
    assert "9876543210" in profile.phone.value
    assert profile.highest_degree.value == "B.Tech"
    assert "University" in profile.university.value
    assert profile.years_of_experience.value == 3.0
    assert len(profile.certifications) >= 1
    assert len(profile.internship_entries) >= 1
    assert len(profile.projects) >= 1
    assert profile.overall_confidence > 70.0


def test_absent_fields_stay_unavailable_not_invented():
    sparse = "Experienced with Python, SQL, and Docker in cloud deployments."
    profile = extract_resume_profile(sparse)
    assert profile.candidate_name.value is None
    assert profile.email.value is None
    assert profile.phone.value is None
    assert profile.highest_degree.value is None
    assert profile.years_of_experience.value is None
    assert profile.email.status == "Information unavailable"


def test_experience_interval_merging_avoids_double_counting():
    text = (
        "Experience\n"
        "Backend Developer, Alpha Ltd (2020 - 2023)\n"
        "Freelance Python Consultant (2021 - 2024)\n"
    )
    profile = extract_resume_profile(text)
    # Overlapping 2020-2023 and 2021-2024 merges to 2020-2024 = 4.0 years (NOT 6.0!)
    assert profile.years_of_experience.value == 4.0


def test_real_kaggle_resume_csv_sample_if_available():
    if not KAGGLE_RESUME_CSV or not KAGGLE_RESUME_CSV.exists():
        pytest.skip("Kaggle Resume.csv not available.")
    df = pd.read_csv(KAGGLE_RESUME_CSV)
    it_row = df[df["Category"] == "INFORMATION-TECHNOLOGY"].iloc[0]
    profile = extract_resume_profile(str(it_row["Resume_str"]))
    assert len(profile.skills) >= 3
    assert profile.overall_confidence > 0


def test_onet_hot_technologies_loads_if_available():
    if not ONET_EXCEL_DIR or not (ONET_EXCEL_DIR / "Software Skills.xlsx").exists():
        pytest.skip("O*NET Software Skills.xlsx not available.")
    tech = load_onet_hot_technologies()
    assert len(tech) > 100
