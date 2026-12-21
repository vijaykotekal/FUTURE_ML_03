"""Duplicate resume detection using SHA-256 file hashes and TF-IDF similarity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.resume_parser import compute_sha256

DEFAULT_CONTENT_SIMILARITY_THRESHOLD = 0.92


@dataclass
class DuplicateMatch:
    """Result describing a detected exact or near-duplicate resume."""

    is_duplicate: bool
    match_type: str | None = None  # 'exact_hash' | 'content_similarity' | None
    matched_resume_id: int | None = None
    matched_filename: str | None = None
    similarity_score: float = 0.0


def find_exact_hash_duplicate(
    file_bytes: bytes,
    existing_records: Sequence[tuple[int, str, str]],
) -> DuplicateMatch:
    """Check raw file bytes against existing (resume_id, filename, sha256_hash) records."""
    target_hash = compute_sha256(file_bytes)
    for resume_id, filename, existing_hash in existing_records:
        if existing_hash and existing_hash == target_hash:
            return DuplicateMatch(
                is_duplicate=True,
                match_type="exact_hash",
                matched_resume_id=resume_id,
                matched_filename=filename,
                similarity_score=1.0,
            )
    return DuplicateMatch(is_duplicate=False)


def find_near_duplicate_by_text(
    candidate_text: str,
    existing_texts: Sequence[tuple[int, str, str]],
    threshold: float = DEFAULT_CONTENT_SIMILARITY_THRESHOLD,
) -> DuplicateMatch:
    """Compare resume text against existing (resume_id, filename, raw_text) records.

    Catches re-saved PDFs, DOCX-vs-PDF copies of the same resume, or minor edits.
    """
    cleaned = (candidate_text or "").strip()
    if len(cleaned) < 20 or not existing_texts:
        return DuplicateMatch(is_duplicate=False)

    valid_existing = [(rid, fname, txt.strip()) for rid, fname, txt in existing_texts if txt and len(txt.strip()) >= 20]
    if not valid_existing:
        return DuplicateMatch(is_duplicate=False)

    corpus = [cleaned] + [item[2] for item in valid_existing]
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        matrix = vectorizer.fit_transform(corpus)
        similarities = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except ValueError:
        return DuplicateMatch(is_duplicate=False)

    best_idx = int(similarities.argmax())
    best_score = float(similarities[best_idx])

    if best_score >= threshold:
        matched_id, matched_name, _ = valid_existing[best_idx]
        return DuplicateMatch(
            is_duplicate=True,
            match_type="content_similarity",
            matched_resume_id=matched_id,
            matched_filename=matched_name,
            similarity_score=round(best_score, 4),
        )

    return DuplicateMatch(is_duplicate=False, similarity_score=round(best_score, 4))
