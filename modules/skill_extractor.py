"""Intelligent skill extraction and structured resume field parsing.

Combines:
- Curated multi-domain skill dictionary (plus optional O*NET 31.1 Software Skills)
- Punctuation-safe regex matching for tech terms (C++, C#, .NET, Node.js, etc.)
- Context-aware verification labeling (never invents evidence or absent fields)
- spaCy NER + regex heuristics for contact details, education, certs, experience
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from config.settings import ONET_EXCEL_DIR
from modules.text_preprocessing import normalize_whitespace, split_sentences_with_pages

# ---------------------------------------------------------------------------
# Curated Skill Taxonomy (category -> list of canonical skill names)
# ---------------------------------------------------------------------------

CURATED_SKILLS: dict[str, list[str]] = {
    "Programming Language": [
        "Python", "Java", "C", "C++", "C#", "F#", "JavaScript", "TypeScript",
        "Go", "Golang", "Rust", "Ruby", "PHP", "Kotlin", "Swift", "Scala",
        "R", "SQL", "PL/SQL", "T-SQL", "Bash", "Shell Scripting", "PowerShell",
        "MATLAB", "Dart", "Objective-C", "Perl", "SAS", "COBOL", "Groovy",
        "HTML", "HTML5", "CSS", "CSS3", "Solidity", "Julia",
    ],
    "Framework": [
        "Django", "Flask", "FastAPI", "Spring Boot", "Spring", "Hibernate",
        "React", "React.js", "Next.js", "Nuxt.js", "Angular", "Vue.js",
        "Node.js", "Express.js", "NestJS", "ASP.NET", ".NET", "Laravel",
        "Ruby on Rails", "TensorFlow", "PyTorch", "Keras", "Scikit-learn",
        "XGBoost", "LightGBM", "CatBoost", "Hugging Face", "LangChain",
        "Streamlit", "Gradio", "Pandas", "NumPy", "SciPy", "OpenCV",
        "NLTK", "spaCy", "Statsmodels", "Plotly", "Matplotlib", "Seaborn",
        "Bootstrap", "Tailwind CSS", "jQuery", "Flutter", "React Native",
        "SQLAlchemy", "PySpark",
    ],
    "Cloud & DevOps": [
        "AWS", "Azure", "GCP", "Google Cloud", "Docker", "Kubernetes",
        "Terraform", "Ansible", "Jenkins", "GitHub Actions", "GitLab CI",
        "CircleCI", "CI/CD", "Linux", "Ubuntu", "Unix", "Nginx", "Apache",
        "Helm", "Prometheus", "Grafana", "ELK Stack", "Datadog",
        "Serverless", "AWS Lambda", "EC2", "S3", "RDS", "VPC", "CloudFormation",
        "ECS", "EKS", "Azure DevOps", "OpenShift", "Vagrant", "Heroku", "Vercel",
    ],
    "Database & Data": [
        "MySQL", "PostgreSQL", "SQLite", "Oracle", "SQL Server", "MongoDB",
        "Redis", "Cassandra", "Elasticsearch", "DynamoDB", "Firebase",
        "Firestore", "Neo4j", "MariaDB", "Snowflake", "BigQuery", "Redshift",
        "Databricks", "Apache Spark", "Hadoop", "Hive", "Kafka", "RabbitMQ",
        "Airflow", "dbt", "ETL", "Data Warehousing", "Data Engineering",
        "Tableau", "Power BI", "Looker", "Excel", "Google Sheets", "SPSS",
    ],
    "Tools & Technologies": [
        "Git", "GitHub", "GitLab", "Bitbucket", "Jira", "Confluence", "Trello",
        "Postman", "Swagger", "OpenAPI", "REST API", "GraphQL", "gRPC", "SOAP",
        "Microservices", "WebSockets", "TCP/IP", "HTTP", "OAuth", "JWT",
        "Pytest", "JUnit", "Unit Testing", "Selenium", "Playwright", "Cypress",
        "Jupyter", "VS Code", "IntelliJ", "PyCharm", "Docker Compose",
        "Figma", "Adobe Photoshop", "Adobe Illustrator", "Adobe XD", "Canva",
        "AutoCAD", "SolidWorks", "CATIA", "ANSYS", "SAP", "Salesforce",
        "ServiceNow", "Workday", "HubSpot", "ERP", "CRM", "QuickBooks",
        "Tally", "Zoho", "Shopify", "WordPress",
    ],
    "AI / ML & Analytics": [
        "Machine Learning", "Deep Learning", "Natural Language Processing",
        "Computer Vision", "TF-IDF", "Cosine Similarity", "Feature Engineering",
        "Time Series", "Regression", "Classification", "Clustering",
        "Statistics", "Statistical Analysis", "Probability", "A/B Testing",
        "Data Analysis", "Data Analytics", "Data Visualization", "Data Science",
        "Predictive Modeling", "MLOps", "LLM", "Large Language Models",
        "RAG", "Generative AI", "Prompt Engineering", "Reinforcement Learning",
        "Neural Networks", "Transformers", "BERT", "SHAP", "Hyperparameter Tuning",
        "Cross-Validation", "Exploratory Data Analysis", "EDA", "NLP",
    ],
    "Professional Skill": [
        "Communication", "Leadership", "Project Management", "Agile", "Scrum",
        "Kanban", "Problem Solving", "Critical Thinking", "Teamwork",
        "Collaboration", "Time Management", "Stakeholder Management",
        "Mentoring", "Coaching", "Negotiation", "Presentation",
        "Public Speaking", "Strategic Planning", "Analytical Thinking",
        "Decision Making", "Adaptability", "Customer Service",
        "Client Relationship Management", "Business Analysis",
        "Business Development", "Financial Analysis", "Accounting", "Auditing",
        "Taxation", "GAAP", "Compliance", "Risk Management",
        "Recruitment", "Talent Acquisition", "Onboarding", "Payroll",
        "Employee Relations", "Performance Management", "Budgeting",
        "Forecasting", "Quality Assurance", "Operations Management",
        "Supply Chain", "Inventory Management", "Procurement", "Logistics",
        "Digital Marketing", "Marketing Strategy", "SEO", "SEM",
        "Content Creation", "Social Media Marketing", "Copywriting",
        "Sales", "Lead Generation", "Contract Negotiation", "Vendor Management",
        "Documentation", "Technical Writing", "Reporting", "Troubleshooting",
    ],
}

# Alias map: lowercase variation -> canonical skill name
SKILL_ALIASES: dict[str, str] = {
    "sklearn": "Scikit-learn",
    "scikit learn": "Scikit-learn",
    "postgres": "PostgreSQL",
    "psql": "PostgreSQL",
    "k8s": "Kubernetes",
    "nodejs": "Node.js",
    "node js": "Node.js",
    "reactjs": "React.js",
    "nextjs": "Next.js",
    "vuejs": "Vue.js",
    "expressjs": "Express.js",
    "aspdotnet": "ASP.NET",
    "dotnet": ".NET",
    "golang": "Go",
    "js": "JavaScript",
    "ts": "TypeScript",
    "py": "Python",
    "google cloud platform": "GCP",
    "amazon web services": "AWS",
    "microsoft azure": "Azure",
    "powerbi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "restful api": "REST API",
    "rest apis": "REST API",
    "restful apis": "REST API",
    "cicd": "CI/CD",
    "ci cd": "CI/CD",
    "nlp": "Natural Language Processing",
    "cv": "Computer Vision",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "genai": "Generative AI",
    "gen ai": "Generative AI",
    "llms": "Large Language Models",
    "llm": "Large Language Models",
    "eda": "Exploratory Data Analysis",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "plsql": "PL/SQL",
    "spring-boot": "Spring Boot",
    "hugging-face": "Hugging Face",
    "huggingface": "Hugging Face",
    "mysql db": "MySQL",
    "mongo": "MongoDB",
    "tfidf": "TF-IDF",
    "tf idf": "TF-IDF",
    "unit tests": "Unit Testing",
    "automated testing": "Quality Assurance",
}

# Short/ambiguous skills requiring strict case-sensitive or technical-context checks
_CASE_SENSITIVE_SHORT: frozenset[str] = frozenset({"C", "R", "Go", "SAS"})
_AMBIGUOUS_ALIASES: frozenset[str] = frozenset({"cv", "py", "ts"})

# Action / project context keywords indicating genuine hands-on usage vs. bare listing
_STRONG_CONTEXT_WORDS: re.Pattern[str] = re.compile(
    r"\b(developed|built|implemented|designed|engineered|deployed|architected|"
    r"created|trained|optimized|automated|managed|led|maintained|integrated|"
    r"configured|analyzed|tested|migrated|using|worked\s+with|experience\s+(?:in|with)|"
    r"proficient\s+in|hands-on|project|internship|production|pipeline|api|model|app|application)\b",
    re.IGNORECASE,
)

# Section heading keywords for resume parsing
_SECTION_HEADERS: dict[str, tuple[str, ...]] = {
    "education": ("education", "academic", "qualifications", "academic background"),
    "experience": ("experience", "work history", "employment", "professional experience", "internship", "internships"),
    "projects": ("projects", "academic projects", "key projects", "personal projects"),
    "certifications": ("certifications", "certificates", "licenses", "courses & certifications", "training"),
    "skills": ("skills", "technical skills", "core competencies", "technologies", "expertise"),
    "summary": ("summary", "objective", "profile", "about me", "career objective"),
}

_NON_NAME_WORDS: frozenset[str] = frozenset(
    {
        "resume", "cv", "curriculum", "vitae", "profile", "summary", "objective",
        "skills", "experience", "education", "projects", "certifications", "contact",
        "information", "technology", "engineer", "developer", "analyst", "manager",
        "accountant", "consultant", "designer", "intern", "student", "page",
        "linkedin", "github", "email", "phone", "mobile", "address", "software",
        "data", "science", "machine", "learning", "senior", "junior", "lead",
        "specialist", "coordinator", "administrator", "hr", "finance", "sales",
        "teacher", "chef", "advocate", "banking", "healthcare", "aviation",
        "automobile", "agriculture", "construction", "fitness", "bpo", "arts",
        "apparel", "digital", "media", "public", "relations", "business",
    }
)

_DEGREE_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:Ph\.?D\.?|Doctor(?:ate)?(?:\s+of\s+Philosophy)?)\b", "PhD"),
    (r"\b(?:M\.?Tech|Master\s+of\s+Technology)\b", "M.Tech"),
    (r"\b(?:M\.?E\.?|Master\s+of\s+Engineering)\b", "M.E."),
    (r"\b(?:M\.?S\.?|M\.?Sc\.?|Master\s+of\s+Science)\b", "M.S. / M.Sc"),
    (r"\b(?:MBA|Master\s+of\s+Business\s+Administration)\b", "MBA"),
    (r"\b(?:MCA|Master\s+of\s+Computer\s+Applications)\b", "MCA"),
    (r"\b(?:M\.?Com|Master\s+of\s+Commerce)\b", "M.Com"),
    (r"\b(?:B\.?Tech|Bachelor\s+of\s+Technology)\b", "B.Tech"),
    (r"\b(?:B\.?E\.?|Bachelor\s+of\s+Engineering)\b", "B.E."),
    (r"\b(?:B\.?Sc\.?|B\.?S\.?|Bachelor\s+of\s+Science)\b", "B.Sc / B.S."),
    (r"\b(?:BCA|Bachelor\s+of\s+Computer\s+Applications)\b", "BCA"),
    (r"\b(?:BBA|Bachelor\s+of\s+Business\s+Administration)\b", "BBA"),
    (r"\b(?:B\.?Com|Bachelor\s+of\s+Commerce)\b", "B.Com"),
    (r"\b(?:B\.?A\.?|Bachelor\s+of\s+Arts)\b", "B.A."),
    (r"\b(?:Bachelor(?:'s)?(?:\s+Degree)?)\b", "Bachelor's"),
    (r"\b(?:Master(?:'s)?(?:\s+Degree)?)\b", "Master's"),
    (r"\b(?:Diploma)\b", "Diploma"),
    (r"\b(?:High\s+School|HSC|SSC|12th|10th)\b", "High School"),
]

_DEGREE_RANK: dict[str, int] = {
    "PhD": 5,
    "M.Tech": 4, "M.E.": 4, "M.S. / M.Sc": 4, "MBA": 4, "MCA": 4, "M.Com": 4, "Master's": 4,
    "B.Tech": 3, "B.E.": 3, "B.Sc / B.S.": 3, "BCA": 3, "BBA": 3, "B.Com": 3, "B.A.": 3, "Bachelor's": 3,
    "Diploma": 2,
    "High School": 1,
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ExtractedSkillItem:
    """One skill identified from a resume or JD along with traceability metadata."""

    skill_name: str
    normalized_key: str
    category: str
    mention_count: int = 1
    evidence_sentence: str | None = None
    page_number: int | None = None
    verification_status: str = "Requires manual verification"
    confidence: float = 0.6


@dataclass
class FieldEvidence:
    """A single extracted field together with its source text, page, and confidence."""

    value: Any = None
    source_text: str | None = None
    page_number: int | None = None
    confidence: float = 0.0
    status: str = "Information unavailable"


@dataclass
class ParsedResumeProfile:
    """Structured candidate profile extracted strictly from resume text."""

    candidate_name: FieldEvidence = field(default_factory=FieldEvidence)
    email: FieldEvidence = field(default_factory=FieldEvidence)
    phone: FieldEvidence = field(default_factory=FieldEvidence)
    highest_degree: FieldEvidence = field(default_factory=FieldEvidence)
    university: FieldEvidence = field(default_factory=FieldEvidence)
    education_entries: list[str] = field(default_factory=list)
    skills: list[ExtractedSkillItem] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    experience_entries: list[str] = field(default_factory=list)
    internship_entries: list[str] = field(default_factory=list)
    years_of_experience: FieldEvidence = field(default_factory=FieldEvidence)
    overall_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Lazy NLP & Optional O*NET Loading
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_spacy_model():
    """Load lightweight spaCy model once; returns None gracefully if unavailable."""
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


@lru_cache(maxsize=1)
def load_onet_hot_technologies(excel_dir: Path | None = None) -> dict[str, str]:
    """Optionally load Hot / In-Demand software skills from O*NET 31.1 Excel file.

    Returns mapping of {lowercase_term: display_name}. Safe no-op if unavailable.
    """
    target_dir = excel_dir or ONET_EXCEL_DIR
    if not target_dir:
        return {}
    fp = target_dir / "Software Skills.xlsx"
    if not fp.exists():
        return {}
    try:
        import pandas as pd

        df = pd.read_excel(fp, usecols=["Workplace Example", "Hot Technology", "In Demand"])
        filtered = df[(df["Hot Technology"] == "Y") | (df["In Demand"] == "Y")]
        result: dict[str, str] = {}
        for val in filtered["Workplace Example"].dropna().unique():
            name = str(val).strip()
            # Skip overly verbose software descriptions
            if 2 <= len(name) <= 35 and not re.search(r"[,;()]", name):
                result[name.lower()] = name
        return result
    except Exception:
        return {}


@lru_cache(maxsize=1)
def _build_skill_catalog(include_onet: bool = False) -> tuple[dict[str, tuple[str, str]], list[tuple[str, re.Pattern[str], str, str]]]:
    """Build normalized lookup and compiled regex patterns for all known skills."""
    canonical_map: dict[str, tuple[str, str]] = {}  # lower_key -> (canonical_name, category)

    for category, skills in CURATED_SKILLS.items():
        for skill in skills:
            canonical_map[skill.lower()] = (skill, category)

    if include_onet:
        for low, disp in load_onet_hot_technologies().items():
            if low not in canonical_map:
                canonical_map[low] = (disp, "Tools & Technologies")

    # Build match list: (lookup_term, compiled_regex, canonical_name, category)
    patterns: list[tuple[str, re.Pattern[str], str, str]] = []

    def _compile_pattern(term: str, case_sensitive: bool = False) -> re.Pattern[str]:
        escaped = re.escape(term)
        # Allow punctuation-aware boundaries so C++, C#, .NET, Node.js match cleanly
        left = r"(?<![A-Za-z0-9_])"
        right = r"(?![A-Za-z0-9_+#])" if not term.endswith(("+", "#")) else r"(?![A-Za-z0-9_])"
        flags = 0 if case_sensitive else re.IGNORECASE
        return re.compile(f"{left}{escaped}{right}", flags)

    seen_terms: set[str] = set()

    # Curated canonical skills first (skip ambiguous single-letter terms for special handling)
    for low_key, (canon, category) in sorted(canonical_map.items(), key=lambda kv: -len(kv[0])):
        if canon in _CASE_SENSITIVE_SHORT:
            continue
        patterns.append((low_key, _compile_pattern(canon), canon, category))
        seen_terms.add(low_key)

    # Aliases (excluding ambiguous CV/PY/TS short forms unless uppercase)
    for alias, canon in sorted(SKILL_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in seen_terms or alias in _AMBIGUOUS_ALIASES:
            continue
        canon_info = canonical_map.get(canon.lower())
        if canon_info:
            canon_name, cat = canon_info
            # Require uppercase for ultra-short acronyms like ML/DL/JS to reduce noise
            case_sens = len(alias) <= 2
            term = alias.upper() if case_sens else alias
            patterns.append((alias, _compile_pattern(term, case_sensitive=case_sens), canon_name, cat))
            seen_terms.add(alias)

    return canonical_map, patterns


def _match_short_skills(sentence: str) -> list[tuple[str, str]]:
    """Carefully detect short ambiguous languages (C, R, Go, SAS) only in clear context."""
    found: list[tuple[str, str]] = []
    # Match "C" only when paired with tech punctuation/list or not followed by '.' (e.g. 'C,' 'C/' 'C and')
    if re.search(r"(?<![A-Za-z0-9_.])C(?=\s*[,/|&)]|\s+(?:and|programming|language|compiler|code|C\+\+)|\b\s*$)", sentence):
        if not re.search(r"\bC\.\s|\bOption\s+C\b|\bVitamin\s+C\b|\bC\s+Level\b", sentence):
            # Guard against standalone middle initials like "John C Smith"
            if re.search(r"\b(?:C,|C/|C\s+programming|C\s+language|C\s+and\s+C\+\+|Python,\s*C\b|Java,\s*C\b|C\+\+,\s*C\b)", sentence):
                found.append(("C", "Programming Language"))
    if re.search(r"\bR\s+(?:programming|language|Studio|Markdown|scripts?|packages?)\b|\b(?:Python|SQL|SAS)[,\s/]+R\b|\bR[,\s/]+(?:Python|SQL|SAS|Tableau)\b", sentence):
        found.append(("R", "Programming Language"))
    if re.search(r"\b(?:Golang|Go\s+programming|Go\s+language|Go\s+services?|in\s+Go(?=[,.;\s]|$)|using\s+Go(?=[,.;\s]|$))", sentence):
        found.append(("Go", "Programming Language"))
    if re.search(r"\bSAS\b", sentence):
        found.append(("SAS", "Programming Language"))
    return found


def extract_skills(
    text: str,
    pages: list[tuple[int, str]] | None = None,
    include_onet: bool = False,
) -> list[ExtractedSkillItem]:
    """Extract skills with exact supporting sentence, page reference & verification status."""
    if not text or not text.strip():
        return []

    _, patterns = _build_skill_catalog(include_onet=include_onet)
    chunks = split_sentences_with_pages(text, pages=pages)

    # normalized_key -> accumulator dict
    acc: dict[str, dict[str, Any]] = {}

    def _register(canon: str, category: str, sentence: str, page_num: int | None) -> None:
        key = canon.lower()
        has_context = bool(_STRONG_CONTEXT_WORDS.search(sentence))
        if key not in acc:
            acc[key] = {
                "skill_name": canon,
                "normalized_key": key,
                "category": category,
                "mention_count": 1,
                "evidence_sentence": sentence[:320],
                "page_number": page_num,
                "has_context": has_context,
            }
        else:
            acc[key]["mention_count"] += 1
            # Prefer a sentence with strong project/experience context as primary evidence
            if has_context and not acc[key]["has_context"]:
                acc[key]["evidence_sentence"] = sentence[:320]
                acc[key]["page_number"] = page_num
                acc[key]["has_context"] = True

    for page_num, sentence in chunks:
        matched_in_sentence: set[str] = set()
        for _, pat, canon, category in patterns:
            if pat.search(sentence):
                ckey = canon.lower()
                if ckey not in matched_in_sentence:
                    _register(canon, category, sentence, page_num)
                    matched_in_sentence.add(ckey)

        for canon, category in _match_short_skills(sentence):
            ckey = canon.lower()
            if ckey not in matched_in_sentence:
                _register(canon, category, sentence, page_num)
                matched_in_sentence.add(ckey)

    items: list[ExtractedSkillItem] = []
    for data in acc.values():
        mentions = data["mention_count"]
        has_ctx = data["has_context"]
        if mentions >= 2 or has_ctx:
            status = "Verified from resume text"
            confidence = min(0.98, 0.72 + 0.08 * min(mentions, 3) + (0.06 if has_ctx else 0.0))
        else:
            status = "Requires manual verification"
            confidence = 0.55

        items.append(
            ExtractedSkillItem(
                skill_name=data["skill_name"],
                normalized_key=data["normalized_key"],
                category=data["category"],
                mention_count=mentions,
                evidence_sentence=data["evidence_sentence"],
                page_number=data["page_number"],
                verification_status=status,
                confidence=round(confidence, 2),
            )
        )

    # Sort deterministically: category then mention count desc then name
    items.sort(key=lambda s: (-s.mention_count, s.category, s.skill_name.lower()))
    return items


# ---------------------------------------------------------------------------
# Section Splitting & Field Extraction Helpers
# ---------------------------------------------------------------------------

def _split_into_sections(text: str) -> dict[str, list[str]]:
    """Group resume lines under detected canonical sections."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for raw_line in normalize_whitespace(text).split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        clean_header = re.sub(r"[^a-zA-Z&\s]", "", line).strip().lower()
        matched_section: str | None = None
        if len(clean_header.split()) <= 4:
            for sec_name, keywords in _SECTION_HEADERS.items():
                if clean_header in keywords:
                    matched_section = sec_name
                    break
        if matched_section:
            current = matched_section
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return sections


def _extract_email(chunks: list[tuple[int | None, str]]) -> FieldEvidence:
    pat = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    for page_num, sent in chunks:
        m = pat.search(sent)
        if m:
            return FieldEvidence(
                value=m.group(0).lower(),
                source_text=sent[:200],
                page_number=page_num,
                confidence=0.98,
                status="Verified from resume text",
            )
    return FieldEvidence()


def _extract_phone(chunks: list[tuple[int | None, str]]) -> FieldEvidence:
    pat = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,6}")
    for page_num, sent in chunks:
        for m in pat.finditer(sent):
            raw = m.group(0).strip()
            digits = re.sub(r"\D", "", raw)
            # Avoid matching year ranges like 2020-2024
            if 10 <= len(digits) <= 13:
                return FieldEvidence(
                    value=raw,
                    source_text=sent[:200],
                    page_number=page_num,
                    confidence=0.90,
                    status="Verified from resume text",
                )
    return FieldEvidence()


def _extract_name(chunks: list[tuple[int | None, str]]) -> FieldEvidence:
    """Heuristically extract candidate name from top lines; returns unavailable if unsure."""
    top_chunks = chunks[:8]
    for page_num, line in top_chunks:
        # Skip email/phone/URL lines
        if "@" in line or "http" in line.lower() or re.search(r"\d{4,}", line):
            continue
        words = line.replace("|", " ").split()
        if 2 <= len(words) <= 4 and all(re.match(r"^[A-Za-z][A-Za-z.'-]*$", w) for w in words):
            lowered = {w.lower().strip(".,") for w in words}
            if not (lowered & _NON_NAME_WORDS):
                return FieldEvidence(
                    value=" ".join(w.title() if w.isupper() else w for w in words),
                    source_text=line[:150],
                    page_number=page_num,
                    confidence=0.78,
                    status="Extraction uncertain",
                )

    nlp = _load_spacy_model()
    if nlp and top_chunks:
        header_text = "\n".join(line for _, line in top_chunks)
        doc = nlp(header_text[:600])
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                words = ent.text.strip().split()
                if 2 <= len(words) <= 4 and not ({w.lower() for w in words} & _NON_NAME_WORDS):
                    return FieldEvidence(
                        value=ent.text.strip(),
                        source_text=ent.text.strip(),
                        page_number=top_chunks[0][0],
                        confidence=0.68,
                        status="Extraction uncertain",
                    )

    return FieldEvidence()


def _extract_education(
    chunks: list[tuple[int | None, str]],
    sections: dict[str, list[str]],
) -> tuple[FieldEvidence, FieldEvidence, list[str]]:
    best_degree: str | None = None
    best_rank = -1
    degree_src: str | None = None
    degree_page: int | None = None

    uni_pat = re.compile(
        r"\b([A-Z][A-Za-z&.,' ]{2,65}(?:University|Institute\s+of\s+Technology|College|Institute|School\s+of\s+[A-Za-z ]+|IIT|NIT|IIIT|BITS))\b"
    )
    university_ev = FieldEvidence()

    for page_num, sent in chunks:
        for pat_str, canon_deg in _DEGREE_PATTERNS:
            if re.search(pat_str, sent, re.IGNORECASE):
                rank = _DEGREE_RANK.get(canon_deg, 0)
                if rank > best_rank:
                    best_rank = rank
                    best_degree = canon_deg
                    degree_src = sent[:240]
                    degree_page = page_num

        if university_ev.value is None:
            um = uni_pat.search(sent)
            if um:
                university_ev = FieldEvidence(
                    value=um.group(1).strip(" ,.-"),
                    source_text=sent[:240],
                    page_number=page_num,
                    confidence=0.80,
                    status="Verified from resume text",
                )

    degree_ev = (
        FieldEvidence(
            value=best_degree,
            source_text=degree_src,
            page_number=degree_page,
            confidence=0.88,
            status="Verified from resume text",
        )
        if best_degree
        else FieldEvidence()
    )

    edu_entries = sections.get("education", [])[:12]
    return degree_ev, university_ev, edu_entries


def _merge_intervals(intervals: list[tuple[float, float]]) -> float:
    """Merge overlapping [start_year, end_year] ranges so concurrent jobs aren't double-counted."""
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_iv[0]]
    for start, end in sorted_iv[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return sum(max(0.0, end - start) for start, end in merged)


def _extract_years_of_experience(
    chunks: list[tuple[int | None, str]],
    sections: dict[str, list[str]],
) -> FieldEvidence:
    """Infer years of experience from explicit statements or experience-section date ranges."""
    explicit_pat = re.compile(
        r"\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:professional\s+|work\s+|relevant\s+|industry\s+)?experience\b",
        re.IGNORECASE,
    )
    for page_num, sent in chunks:
        m = explicit_pat.search(sent)
        if m:
            yrs = float(m.group(1))
            if 0.0 <= yrs <= 50.0:
                return FieldEvidence(
                    value=round(yrs, 1),
                    source_text=sent[:220],
                    page_number=page_num,
                    confidence=0.90,
                    status="Verified from resume text",
                )

    # Fallback: merge year ranges ONLY inside the Experience section (avoid education years!)
    exp_lines = sections.get("experience", [])
    if exp_lines:
        current_year = float(datetime.now().year)
        range_pat = re.compile(r"\b(19\d{2}|20\d{2})\s*[-–—to]+\s*(19\d{2}|20\d{2}|present|current|now)\b", re.IGNORECASE)
        intervals: list[tuple[float, float]] = []
        matched_line: str | None = None
        for line in exp_lines:
            for m in range_pat.finditer(line):
                start = float(m.group(1))
                end_raw = m.group(2).lower()
                end = current_year if end_raw in ("present", "current", "now") else float(end_raw)
                if 1980 <= start <= current_year and start <= end <= current_year + 1:
                    intervals.append((start, end))
                    matched_line = matched_line or line[:220]
        if intervals:
            total = _merge_intervals(intervals)
            if 0.0 <= total <= 50.0:
                return FieldEvidence(
                    value=round(total, 1),
                    source_text=matched_line,
                    page_number=None,
                    confidence=0.65,
                    status="Requires manual verification",
                )

    return FieldEvidence()


def _extract_certifications(sections: dict[str, list[str]], chunks: list[tuple[int | None, str]]) -> list[str]:
    certs = list(sections.get("certifications", [])[:15])
    if not certs:
        cert_pat = re.compile(
            r"\b(?:AWS Certified|Azure Fundamentals|Google Cloud Certified|PMP|CPA|CFA|"
            r"CISSP|CompTIA|CCNA|Certified Scrum Master|CSM|Oracle Certified|"
            r"TensorFlow Developer Certificate|Microsoft Certified)\b[^.\n]{0,80}",
            re.IGNORECASE,
        )
        seen: set[str] = set()
        for _, sent in chunks:
            m = cert_pat.search(sent)
            if m:
                val = m.group(0).strip()
                if val.lower() not in seen:
                    certs.append(val)
                    seen.add(val.lower())
    return certs[:15]


# ---------------------------------------------------------------------------
# Public Profile Parser
# ---------------------------------------------------------------------------

def extract_resume_profile(
    raw_text: str,
    pages: list[tuple[int, str]] | None = None,
    include_onet: bool = False,
) -> ParsedResumeProfile:
    """Parse a resume into structured, evidence-backed candidate fields.

    Never invents missing values — unavailable fields remain None with status
    'Information unavailable'.
    """
    if not raw_text or not raw_text.strip():
        return ParsedResumeProfile()

    chunks = split_sentences_with_pages(raw_text, pages=pages)
    sections = _split_into_sections(raw_text)

    name_ev = _extract_name(chunks)
    email_ev = _extract_email(chunks)
    phone_ev = _extract_phone(chunks)
    degree_ev, uni_ev, edu_entries = _extract_education(chunks, sections)
    years_ev = _extract_years_of_experience(chunks, sections)
    skills = extract_skills(raw_text, pages=pages, include_onet=include_onet)
    certs = _extract_certifications(sections, chunks)

    projects = sections.get("projects", [])[:20]
    exp_lines = sections.get("experience", [])[:30]
    intern_lines = [l for l in exp_lines if "intern" in l.lower()]

    # Confidence reflects how much real structured information was extractable
    score_parts = [
        20.0 if email_ev.value else 0.0,
        15.0 if phone_ev.value else 0.0,
        15.0 if name_ev.value else 0.0,
        15.0 if degree_ev.value else 0.0,
        15.0 if years_ev.value is not None else 0.0,
        20.0 if len(skills) >= 3 else (10.0 if skills else 0.0),
    ]
    overall_conf = round(sum(score_parts), 1)

    return ParsedResumeProfile(
        candidate_name=name_ev,
        email=email_ev,
        phone=phone_ev,
        highest_degree=degree_ev,
        university=uni_ev,
        education_entries=edu_entries,
        skills=skills,
        certifications=certs,
        projects=projects,
        experience_entries=exp_lines,
        internship_entries=intern_lines,
        years_of_experience=years_ev,
        overall_confidence=overall_conf,
    )
