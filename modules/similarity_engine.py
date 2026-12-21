"""TF-IDF vectorization and Cosine Similarity engine for HireSense AI.

Measures vocabulary and phrasing overlap between preprocessed job descriptions
and resumes while preserving technical terms (C++, C#, .NET, Node.js, AWS).

IMPORTANT: Text similarity measures phrasing overlap, NOT actual candidate
suitability. Always combine it with verified skill matching and human review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.text_preprocessing import preprocess_text


@dataclass
class SimilarityResult:
    """Pairwise TF-IDF cosine similarity between one resume and one job description."""

    cosine_raw: float  # [0.0, 1.0]
    similarity_score: float  # [0.0, 100.0]
    shared_terms: list[str] = field(default_factory=list)
    note: str = (
        "TF-IDF cosine similarity measures wording overlap, not overall job suitability."
    )


def _strip_sensitive_terms(text: str, terms_to_mask: Sequence[str] | None) -> str:
    """Remove candidate name/contact tokens before vectorizing for fairness."""
    if not text or not terms_to_mask:
        return text
    cleaned = text
    for term in terms_to_mask:
        if term and len(term.strip()) >= 2:
            for part in term.strip().split():
                if len(part) >= 2:
                    cleaned = cleaned.replace(part, " ")
                    cleaned = cleaned.replace(part.lower(), " ")
                    cleaned = cleaned.replace(part.upper(), " ")
    return cleaned


def compute_batch_similarity(
    job_text: str,
    resume_texts: Sequence[str],
    sensitive_terms_per_resume: Sequence[Sequence[str]] | None = None,
    top_terms: int = 10,
) -> list[SimilarityResult]:
    """Compute reproducible TF-IDF cosine similarity of multiple resumes against one JD."""
    if not resume_texts:
        return []

    clean_jd = preprocess_text(job_text or "")
    if not clean_jd:
        return [
            SimilarityResult(
                cosine_raw=0.0,
                similarity_score=0.0,
                shared_terms=[],
                note="Job description contains no indexable text after preprocessing.",
            )
            for _ in resume_texts
        ]

    clean_resumes: list[str] = []
    for idx, rtext in enumerate(resume_texts):
        masked = rtext or ""
        if sensitive_terms_per_resume and idx < len(sensitive_terms_per_resume):
            masked = _strip_sensitive_terms(masked, sensitive_terms_per_resume[idx])
        clean_resumes.append(preprocess_text(masked))

    corpus = [clean_jd] + clean_resumes
    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=8000,
        )
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return [
            SimilarityResult(cosine_raw=0.0, similarity_score=0.0, shared_terms=[])
            for _ in resume_texts
        ]

    jd_vec = matrix[0:1]
    res_matrix = matrix[1:]
    raw_sims = cosine_similarity(jd_vec, res_matrix).flatten()
    feature_names = vectorizer.get_feature_names_out()
    jd_array = jd_vec.toarray().flatten()

    results: list[SimilarityResult] = []
    for idx, sim_val in enumerate(raw_sims):
        if not clean_resumes[idx]:
            results.append(
                SimilarityResult(
                    cosine_raw=0.0,
                    similarity_score=0.0,
                    shared_terms=[],
                    note="Resume contains no indexable text after preprocessing.",
                )
            )
            continue

        clamped_raw = float(np.clip(sim_val, 0.0, 1.0))
        res_array = res_matrix[idx].toarray().flatten()
        # Element-wise product highlights terms driving the cosine similarity score
        contrib = jd_array * res_array
        nz_indices = np.where(contrib > 0)[0]
        top_idx = nz_indices[np.argsort(contrib[nz_indices])[::-1][:top_terms]]
        shared = [str(feature_names[i]) for i in top_idx]

        results.append(
            SimilarityResult(
                cosine_raw=round(clamped_raw, 4),
                similarity_score=round(clamped_raw * 100.0, 2),
                shared_terms=shared,
            )
        )

    return results


def compute_single_similarity(
    job_text: str,
    resume_text: str,
    sensitive_terms: Sequence[str] | None = None,
    top_terms: int = 10,
) -> SimilarityResult:
    """Convenience wrapper to compare a single resume against a job description."""
    masked = [sensitive_terms] if sensitive_terms else None
    return compute_batch_similarity(
        job_text=job_text,
        resume_texts=[resume_text],
        sensitive_terms_per_resume=masked,
        top_terms=top_terms,
    )[0]
