"""Unit tests for Phase 6 TF-IDF similarity engine."""

from __future__ import annotations

from modules.similarity_engine import compute_batch_similarity, compute_single_similarity


def test_identical_texts_score_near_100_and_are_reproducible():
    text = "Python ML Engineer building Scikit-learn pipelines deployed on AWS using Docker and FastAPI."
    res1 = compute_single_similarity(text, text)
    res2 = compute_single_similarity(text, text)
    assert res1.similarity_score >= 99.9
    assert res1.similarity_score == res2.similarity_score
    assert "python" in res1.shared_terms


def test_relevant_resume_beats_unrelated_resume():
    jd = "Looking for a Backend Developer skilled in C++, C#, .NET, Node.js, PostgreSQL, and AWS."
    relevant = "Senior Engineer with experience in C++, C#, .NET APIs, Node.js microservices, PostgreSQL, and AWS."
    unrelated = "Certified Chef experienced in French pastry, kitchen hygiene, menu planning, and inventory."
    results = compute_batch_similarity(jd, [relevant, unrelated])
    assert results[0].similarity_score > results[1].similarity_score
    assert "c_plus_plus" in results[0].shared_terms or "aws" in results[0].shared_terms


def test_empty_inputs_return_zero_safely():
    assert compute_single_similarity("", "Python developer").similarity_score == 0.0
    assert compute_single_similarity("Python developer", "").similarity_score == 0.0
    assert compute_batch_similarity("Python", []) == []


def test_sensitive_name_masking_prevents_name_leakage():
    jd = "Seeking software engineer Alex Johnson experienced in Python."
    r1 = "Alex Johnson skilled in Python and SQL."
    r2 = "Maria Gomez skilled in Python and SQL."
    sim1 = compute_single_similarity(jd, r1, sensitive_terms=["Alex Johnson"])
    sim2 = compute_single_similarity(jd, r2, sensitive_terms=["Maria Gomez"])
    assert abs(sim1.similarity_score - sim2.similarity_score) < 5.0
