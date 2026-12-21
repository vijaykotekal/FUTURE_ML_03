"""Unit tests for Phase 9 Skill Impact Simulator and Resume Version Comparator."""

from __future__ import annotations

from modules.scoring_engine import RequirementItem
from modules.skill_impact_simulator import simulate_requirement_changes
from modules.version_comparator import compare_resume_versions


def test_skill_impact_simulator_reports_exact_requirement_deltas():
    base_reqs = [
        RequirementItem("Python", requirement_type="mandatory", importance_weight=1.0),
        RequirementItem("Docker", requirement_type="mandatory", importance_weight=1.0),
        RequirementItem("AWS", requirement_type="preferred", importance_weight=1.0),
    ]
    # Boost Python (matched), add Kubernetes (missing), remove AWS (missing preferred)
    sim_reqs = [
        RequirementItem("Python", requirement_type="mandatory", importance_weight=4.0),
        RequirementItem("Docker", requirement_type="mandatory", importance_weight=1.0),
        RequirementItem("Kubernetes", requirement_type="mandatory", importance_weight=1.0),
    ]
    res = simulate_requirement_changes(
        candidate_skills=["Python", "SQL"],
        similarity_score=65.0,
        base_requirements=base_reqs,
        sim_requirements=sim_reqs,
        candidate_experience_years=2.0,
        base_min_experience_years=2.0,
        sim_min_experience_years=4.0,
    )
    assert res.delta_final_score != 0.0
    joined = " ".join(res.changes_summary)
    assert "Python" in joined
    assert "Kubernetes" in joined
    assert "AWS" in joined
    assert "experience" in joined.lower()
    assert "does not alter" in res.note.lower()


def test_version_comparator_detects_skills_projects_and_score_delta():
    old_v = {
        "filename": "rahul_v1.pdf",
        "raw_text": "Python developer with SQL and Flask experience.",
        "skills": ["Python", "SQL", "Flask"],
        "projects": ["Inventory CRUD App"],
        "certifications": [],
        "highest_degree": "B.Tech",
        "experience_years": 1.0,
    }
    new_v = {
        "filename": "rahul_v2.pdf",
        "raw_text": "Python ML Engineer skilled in SQL, Scikit-learn, Docker, and AWS deployment.",
        "skills": ["Python", "SQL", "Scikit-learn", "Docker", "AWS"],
        "projects": ["Inventory CRUD App", "Resume Screening NLP App"],
        "certifications": ["AWS Certified Cloud Practitioner"],
        "highest_degree": "B.Tech",
        "experience_years": 2.0,
    }
    reqs = [
        RequirementItem("Python", requirement_type="mandatory", importance_weight=1.0),
        RequirementItem("Scikit-learn", requirement_type="mandatory", importance_weight=1.0),
        RequirementItem("Docker", requirement_type="preferred", importance_weight=1.0),
    ]
    diff = compare_resume_versions(
        old_v,
        new_v,
        job_text="Python ML Engineer with Scikit-learn and Docker experience.",
        job_requirements=reqs,
        job_min_experience_years=2.0,
    )
    assert set(diff.added_skills) == {"AWS", "Docker", "Scikit-learn"}
    assert diff.removed_skills == ["Flask"]
    assert diff.added_projects == ["Resume Screening NLP App"]
    assert diff.added_certifications == ["AWS Certified Cloud Practitioner"]
    assert diff.experience_changed is True
    assert diff.education_changed is False
    assert diff.new_score > diff.old_score
    assert diff.score_delta > 0
    assert "do not automatically indicate" in diff.note.lower()
