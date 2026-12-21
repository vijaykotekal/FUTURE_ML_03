# HireSense AI – Intelligent Resume Screening & Candidate Intelligence Platform

> **Future Interns Machine Learning Internship – Task 3 (2026)**
> An explainable, locally executable, human-in-the-loop NLP recruitment platform built with Python, Scikit-learn, spaCy, NLTK, SQLAlchemy (SQLite), ReportLab, Plotly, and Streamlit.

---

## 1. Problem Statement & Objectives
Recruiters often spend hours manually reviewing hundreds of resumes against job descriptions. Simple keyword searches miss context, while black-box AI scores fail to explain *why* a candidate ranked highly or unfairly penalize missing resume metadata.

**HireSense AI** solves this by:
1. Processing real uploaded **PDF, DOCX, TXT, and ZIP** resume batches with strict validation and duplicate detection (SHA-256 + TF-IDF near-duplicates).
2. Extracting structured candidate fields and skills while preserving **source sentences, page numbers, and extraction confidence** — never inventing absent details.
3. Parsing job descriptions into **mandatory vs. preferred** requirements, minimum experience, and education — with manual recruiter override.
4. Calculating **explainable, configurable weighted scores (0–100)** combining Skill Match, TF-IDF Cosine Similarity, Experience, and Education.
5. Providing transparent **evidence traceability, non-accusatory ambiguity reports, fairness audits, skill-impact simulation, version comparison, reproducible screening history, and downloadable PDF/CSV/Excel reports**.

---

## 2. Key Features
- **Recruiter Dashboard** — live SQLite KPIs, Plotly rankings, skill distribution, job-wise comparisons, and activity logs (zero hardcoded metrics).
- **Batch Upload & Validation** — PDF (`PyMuPDF` + `pdfplumber` fallback), DOCX (paragraphs + layout tables), TXT (multi-encoding), and safe ZIP extraction (zip-slip & zip-bomb guards).
- **Intelligent Resume Parser** — tech-safe preprocessing preserving `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, `AWS`, `Scikit-learn`; curated taxonomy + optional O\*NET 31.1 Software Skills integration; interval-merged experience years.
- **Configurable Weighted Scoring** — editable weights validated to sum to 100%, with **transparent renormalization** when experience or education is unavailable (never silently penalized as `0`).
- **10 Differentiated Intelligence Features**:
  1. Interactive **Skill Impact Simulator** (hypothetical JD requirement/weight changes)
  2. **Resume Evidence Traceability** (exact quote + page reference)
  3. **Resume Ambiguity & Verification Detector** (respectful, non-accusatory flags)
  4. **Candidate Skill Gap Roadmap** (informational learning steps)
  5. **Multi-Job Candidate Intelligence** (one candidate across all active roles)
  6. **Resume Version Comparison** (side-by-side diff + score delta)
  7. **Explainable AI PDF Decision Report** (`ReportLab`)
  8. **Screening Policy & Fairness Audit** (excludes protected attributes, scans JDs, states honest limitations)
  9. **Screening Session Reproducibility** (immutable DB snapshots of weights, requirements, job & algorithm version)
  10. **Candidate Comparison Workspace** (2–5 candidates side by side)
- **Security** — Argon2id password hashing (`argon2-cffi`), Admin & Recruiter role separation, SQLAlchemy ORM (prevents SQL injection), filename sanitization, and timestamped SQLite backups.

---

## 3. System Architecture

```mermaid
flowchart TD
    UI["Streamlit SaaS UI (11 Pages)"] --> SVC["Services Layer (Auth, Resume, Screening)"]
    SVC --> NLP["NLP & Parsing (PyMuPDF, DOCX, spaCy, NLTK)"]
    NLP --> ML["Scoring & Explainability (TF-IDF, Weighted Score, Evidence, Fairness)"]
    ML --> ADV["Analytics (Simulator, Gap Roadmap, Version Diff, Comparison)"]
    SVC --> DB["SQLite Database (SQLAlchemy 2.x ORM — 14 Tables)"]
    ML --> DB
    ADV --> REP["Exports (ReportLab PDF, CSV, Excel)"]
```

---

## 4. Scoring Formula

$$\text{Final Score} = 100 \times \left( w_s \cdot S_{\text{skills}} + w_t \cdot S_{\text{tfidf}} + w_e \cdot S_{\text{exp}} + w_d \cdot S_{\text{edu}} \right)$$

Default weights (configurable, must sum to 100%):
- **Skill Match (`w_s = 50%`)** — split internally as 75% mandatory / 25% preferred, weighted by requirement importance.
- **TF-IDF Cosine Similarity (`w_t = 30%`)** — measures wording overlap (not suitability alone), with personal identifiers masked.
- **Experience Relevance (`w_e = 10%`)** — marked *Unavailable* and renormalized when missing.
- **Education Relevance (`w_d = 10%`)** — marked *Unavailable* and renormalized when missing.

All scores are clamped to `[0, 100]` and reproducible from stored `screening_sessions` snapshots.

---

## 5. Datasets Used (Optional External Sources)
The application works independently with uploaded resumes and optionally connects to:
- **Kaggle Resume Dataset** (`snehaanbhawal/resume-dataset`) — `Resume/Resume.csv` (2,484 rows × 4 cols, 24 categories, 2 duplicate texts) and `data/data/<CATEGORY>/*.pdf` (2,484 PDFs).
- **Kaggle Job Description Dataset** (`ravindrasinghrana/job-description-dataset`) — streamed safely in chunks (1.74 GB); **protected `Preference` column is automatically stripped** before import.
- **O\*NET 31.1 Database** (`db_31_1_excel/Software Skills.xlsx`) — optional Hot/In-Demand technology enrichment.

---

## 6. Installation & Running (Windows PowerShell)

```powershell
# 1. Navigate to the project folder
Set-Location "C:\Users\vijay\OneDrive\Desktop\Future intern\TASK 3\HireSense-AI"

# 2. Create & activate virtual environment (already created if following setup)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies & NLP models
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt_tab')"

# 4. Copy .env.example to .env (adjust EXTERNAL_DATASET_ROOT if using Kaggle CSVs)
Copy-Item .env.example .env -ErrorAction SilentlyContinue

# 5. Initialize SQLite database & run app
streamlit run app.py
```

On first launch, you will be prompted to create your **Admin account** securely (Argon2id hashed).

---

## 7. Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe tests/ -v
```

---

## 8. Responsible AI & Limitations
- HireSense AI is strictly a **human decision-support tool** — it never automatically selects or rejects candidates.
- Excluding protected attributes (name, email, phone, gender, age, religion, caste, marital status, `Preference`) **does not guarantee zero bias**; indirect proxies (university prestige, career gaps, formatting quality, phrasing fluency) can still affect heuristic and TF-IDF metrics.
- TF-IDF cosine similarity captures wording overlap rather than deep semantic understanding.
- Scanned image-only PDFs require optional Tesseract OCR (not bundled).

---

## 9. Future Enhancements
- Local semantic embeddings (`sentence-transformers`) as an optional toggle alongside TF-IDF.
- PostgreSQL production migration via SQLAlchemy.
- Automated email interview scheduling integration (opt-in).
- Batch resume-to-job matching analytics dashboard.
