"""NLP text preprocessing utilities for HireSense AI.

Normalizes resume and job description text while strictly preserving technical
terms that standard tokenizers often corrupt (e.g., C++, C#, .NET, Node.js,
CI/CD, PL/SQL, AWS, Scikit-learn).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable

# Longest/most-specific patterns first so replacements do not collide.
TECH_TERM_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bASP\.NET\b", "aspdotnet"),
    (r"\bADO\.NET\b", "adodotnet"),
    (r"(?<![A-Za-z0-9_])\.NET\b", "dotnet"),
    (r"\bC\+\+(?![A-Za-z0-9])", "c_plus_plus"),
    (r"(?<![A-Za-z0-9])C#(?![A-Za-z0-9])", "c_sharp"),
    (r"(?<![A-Za-z0-9])F#(?![A-Za-z0-9])", "f_sharp"),
    (r"\bObjective-C\b", "objective_c"),
    (r"\bNode\.js\b", "nodejs"),
    (r"\bNext\.js\b", "nextjs"),
    (r"\bNuxt\.js\b", "nuxtjs"),
    (r"\bVue\.js\b", "vuejs"),
    (r"\bReact\.js\b", "reactjs"),
    (r"\bExpress\.js\b", "expressjs"),
    (r"\bAngularJS\b", "angularjs"),
    (r"\bD3\.js\b", "d3js"),
    (r"\bScikit-learn\b", "scikitlearn"),
    (r"\bCI/CD\b", "cicd"),
    (r"\bTCP/IP\b", "tcpip"),
    (r"\bPL/SQL\b", "plsql"),
    (r"\bT-SQL\b", "tsql"),
    (r"\bUI/UX\b", "uiux"),
    (r"\bAI/ML\b", "aiml"),
    (r"\bR&D\b", "research_dev"),
    (r"\bPower\s+BI\b", "powerbi"),
    (r"\bREST\s+APIs?\b", "restapi"),
    (r"\bGraphQL\b", "graphql"),
    (r"\bPyTorch\b", "pytorch"),
    (r"\bTensorFlow\b", "tensorflow"),
    (r"\bSpring\s+Boot\b", "springboot"),
    (r"\bGitHub\s+Actions\b", "githubactions"),
    (r"\bGoogle\s+Cloud\b", "gcp"),
]

_COMPILED_TECH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(pattern, re.IGNORECASE), token)
    for pattern, token in TECH_TERM_REPLACEMENTS
]

# Fallback minimal stop-word list if NLTK stopwords corpus is ever unavailable
_FALLBACK_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "for", "from", "had", "has", "have", "he", "her", "him", "his", "if",
        "in", "into", "is", "it", "its", "of", "on", "or", "our", "she", "such",
        "that", "the", "their", "them", "then", "there", "these", "they", "this",
        "to", "was", "we", "were", "will", "with", "you", "your",
    }
)

# Protected tokens that must never be dropped by stop-word removal or lemmatized away
PROTECTED_TOKENS: frozenset[str] = frozenset(
    {token for _, token in TECH_TERM_REPLACEMENTS}
    | {"aws", "gcp", "azure", "sql", "nlp", "llm", "rag", "api", "git", "css", "html", "etl", "erp", "sap"}
)


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    """Load NLTK English stopwords with graceful fallback."""
    try:
        from nltk.corpus import stopwords

        words = set(stopwords.words("english"))
        return frozenset(words - PROTECTED_TOKENS)
    except Exception:
        return _FALLBACK_STOPWORDS


@lru_cache(maxsize=1)
def _get_lemmatizer():
    """Return NLTK WordNetLemmatizer if available, else None."""
    try:
        from nltk.stem import WordNetLemmatizer

        lem = WordNetLemmatizer()
        # Warm-check corpus availability once
        lem.lemmatize("running")
        return lem
    except Exception:
        return None


def normalize_whitespace(text: str) -> str:
    """Normalize Unicode punctuation/bullets and collapse redundant whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    # Normalize common resume bullet characters to newlines so lines stay clean
    cleaned = re.sub(r"[\u2022\u2023\u25e6\u2043\u2219\u25aa\u25cf\uf0b7•▪●■◆]+", "\n", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal spaces/tabs
    cleaned = re.sub(r"[ \t\f\v]+", " ", cleaned)
    # Limit excessive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def protect_tech_terms(text: str) -> str:
    """Replace punctuation-heavy technical terms with stable alphanumeric tokens."""
    result = text
    for pattern, token in _COMPILED_TECH_PATTERNS:
        result = pattern.sub(f" {token} ", result)
    return result


def split_sentences_with_pages(
    raw_text: str,
    pages: Iterable[tuple[int, str]] | None = None,
) -> list[tuple[int | None, str]]:
    """Split text into meaningful sentence/line chunks paired with page numbers.

    Resume layouts often rely on newlines and bullets rather than periods, so we
    split on both sentence terminators and newlines.
    """
    chunks: list[tuple[int | None, str]] = []

    def _split_block(block: str) -> list[str]:
        norm = normalize_whitespace(block)
        out: list[str] = []
        for line in norm.split("\n"):
            line = line.strip(" -–—:;,|\t")
            if len(line) < 4:
                continue
            # Further split very long paragraphs into sentences
            if len(line) > 180:
                parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line)
                for p in parts:
                    p = p.strip()
                    if len(p) >= 4:
                        out.append(p)
            else:
                out.append(line)
        return out

    if pages:
        for page_num, page_text in pages:
            for sent in _split_block(page_text or ""):
                chunks.append((page_num, sent))
    else:
        for sent in _split_block(raw_text or ""):
            chunks.append((None, sent))

    return chunks


def preprocess_text(
    text: str,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
) -> str:
    """Clean, protect tech terms, tokenize, optionally remove stopwords and lemmatize.

    Suitable as input to TF-IDF vectorization and Cosine Similarity.
    """
    if not text or not text.strip():
        return ""

    cleaned = normalize_whitespace(text)
    cleaned = protect_tech_terms(cleaned)
    cleaned = cleaned.lower()

    # Remove emails and URLs from similarity text so contact details never skew TF-IDF
    cleaned = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " ", cleaned)
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    # Remove standalone phone-like digit groups
    cleaned = re.sub(r"\+?\d[\d\-\s()]{7,}\d", " ", cleaned)

    # Keep alphanumeric + underscores (used by protected tech tokens)
    cleaned = re.sub(r"[^a-z0-9_]+", " ", cleaned)
    tokens = [tok for tok in cleaned.split() if len(tok) >= 2 or tok in {"c", "r"}]

    stop_words = _get_stopwords() if remove_stopwords else frozenset()
    lemmatizer = _get_lemmatizer() if lemmatize else None

    final_tokens: list[str] = []
    for tok in tokens:
        if tok in stop_words:
            continue
        if tok.isdigit():
            continue
        if lemmatizer and tok not in PROTECTED_TOKENS:
            tok = lemmatizer.lemmatize(tok)
        final_tokens.append(tok)

    return " ".join(final_tokens)
