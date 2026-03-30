"""
utils.py — Utility functions for skill extraction, text preprocessing,
           keyword normalization, and ATS optimization helpers
"""

import re
import string
from typing import List, Set, Dict, Tuple


# ─── Master Skill Database ────────────────────────────────────────────────────
# Organized by category — used for skill extraction via keyword matching

SKILL_DATABASE = {
    "programming_languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "c", "go", "golang",
        "rust", "kotlin", "swift", "ruby", "php", "scala", "r", "matlab", "perl",
        "bash", "shell", "powershell", "dart", "lua", "haskell", "elixir",
    ],
    "web_frontend": [
        "html", "css", "react", "reactjs", "angular", "angularjs", "vue", "vuejs",
        "next.js", "nuxt.js", "sass", "less", "bootstrap", "tailwind", "tailwindcss",
        "jquery", "webpack", "vite", "redux", "mobx", "graphql", "rest", "restful",
    ],
    "web_backend": [
        "node.js", "nodejs", "express", "django", "flask", "fastapi", "spring",
        "spring boot", "rails", "laravel", "asp.net", ".net", "nestjs", "gin",
        "fiber", "grpc", "websocket", "microservices",
    ],
    "databases": [
        "sql", "mysql", "postgresql", "postgres", "sqlite", "oracle", "mongodb",
        "redis", "elasticsearch", "cassandra", "dynamodb", "firebase", "supabase",
        "neo4j", "influxdb", "nosql", "prisma", "sqlalchemy",
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s",
        "terraform", "ansible", "jenkins", "github actions", "circleci", "gitlab ci",
        "ci/cd", "devops", "helm", "prometheus", "grafana", "nginx", "apache",
        "linux", "unix", "bash scripting",
    ],
    "machine_learning": [
        "machine learning", "ml", "deep learning", "neural network", "nlp",
        "natural language processing", "computer vision", "cv", "reinforcement learning",
        "supervised learning", "unsupervised learning", "transfer learning",
        "feature engineering", "model deployment", "mlops",
    ],
    "ml_frameworks": [
        "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn", "xgboost",
        "lightgbm", "catboost", "huggingface", "transformers", "spacy", "nltk",
        "opencv", "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
    ],
    "data_engineering": [
        "spark", "apache spark", "hadoop", "kafka", "airflow", "dbt", "snowflake",
        "databricks", "etl", "data pipeline", "data warehouse", "power bi",
        "tableau", "looker", "bigquery", "redshift",
    ],
    "tools_practices": [
        "git", "github", "gitlab", "bitbucket", "jira", "confluence", "agile",
        "scrum", "kanban", "tdd", "bdd", "unit testing", "pytest", "jest",
        "postman", "swagger", "openapi", "vs code", "intellij",
    ],
    "soft_skills": [
        "communication", "leadership", "teamwork", "problem solving", "critical thinking",
        "time management", "project management", "collaboration", "mentoring",
        "presentation", "adaptability",
    ],
    "security": [
        "cybersecurity", "penetration testing", "oauth", "jwt", "ssl", "tls",
        "encryption", "authentication", "authorization", "firewalls", "siem",
    ],
    "mobile": [
        "android", "ios", "react native", "flutter", "swift", "kotlin",
        "xamarin", "ionic", "cordova", "mobile development",
    ],
}

# Flatten to a single set for fast lookup
ALL_SKILLS: Set[str] = set()
SKILL_TO_CATEGORY: Dict[str, str] = {}
for _cat, _skills in SKILL_DATABASE.items():
    for _skill in _skills:
        ALL_SKILLS.add(_skill.lower())
        SKILL_TO_CATEGORY[_skill.lower()] = _cat

# Common skill aliases / normalizations
SKILL_ALIASES = {
    "js":          "javascript",
    "ts":          "typescript",
    "py":          "python",
    "ml":          "machine learning",
    "ai":          "artificial intelligence",
    "k8s":         "kubernetes",
    "cv":          "computer vision",
    "nlp":         "natural language processing",
    "tf":          "tensorflow",
    "sklearn":     "scikit-learn",
    "node":        "node.js",
    "react":       "reactjs",
    "vue":         "vuejs",
    "pg":          "postgresql",
    "postgres":    "postgresql",
    "mongo":       "mongodb",
    "gpt":         "openai gpt",
    "bert":        "bert",
    "llm":         "large language models",
}


# ─── Text Preprocessing ───────────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """Lowercase, remove punctuation (except hyphens in tech terms), normalize."""
    text = text.lower()
    # Preserve compound terms like "machine-learning" → "machine learning"
    text = text.replace("-", " ")
    # Remove punctuation except dots and forward slashes (for versions like "3.9")
    text = re.sub(r"[^\w\s\./]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    """Simple tokenizer — splits on whitespace and punctuation."""
    return re.findall(r"\b\w[\w.+#]*\b", text.lower())


# ─── Skill Extraction ─────────────────────────────────────────────────────────
def extract_skills(text: str) -> Dict[str, List[str]]:
    """
    Extract skills from resume/JD text using keyword matching.
    Handles single-word and multi-word skills.

    Returns:
        dict mapping category → list of found skills
    """
    text_lower = preprocess_text(text)
    found_by_category: Dict[str, List[str]] = {}

    for category, skills in SKILL_DATABASE.items():
        found = []
        for skill in skills:
            skill_lower  = skill.lower().replace("-", " ")
            # Use word boundary matching
            pattern = r"\b" + re.escape(skill_lower) + r"\b"
            if re.search(pattern, text_lower):
                found.append(skill)
        if found:
            found_by_category[category] = list(set(found))

    return found_by_category


def get_flat_skills(text: str) -> Set[str]:
    """
    Return a flat set of all skills found in text (no category grouping).
    """
    skills_by_cat = extract_skills(text)
    flat = set()
    for skills in skills_by_cat.values():
        flat.update(s.lower() for s in skills)
    return flat


def compare_skills(
    resume_text: str,
    jd_text: str,
) -> Dict[str, any]:
    """
    Compare skills found in resume vs job description.

    Returns:
        {
            "resume_skills":   set of skills in resume,
            "jd_skills":       set of skills required in JD,
            "matching":        skills present in both,
            "missing":         skills in JD but not in resume,
            "extra":           skills in resume but not in JD,
            "match_pct":       float 0-100
        }
    """
    resume_skills = get_flat_skills(resume_text)
    jd_skills     = get_flat_skills(jd_text)

    matching = resume_skills & jd_skills
    missing  = jd_skills - resume_skills
    extra    = resume_skills - jd_skills

    match_pct = (len(matching) / len(jd_skills) * 100) if jd_skills else 0.0

    return {
        "resume_skills": resume_skills,
        "jd_skills":     jd_skills,
        "matching":      matching,
        "missing":       missing,
        "extra":         extra,
        "match_pct":     round(match_pct, 1),
    }


# ─── ATS Keyword Extraction ───────────────────────────────────────────────────
def extract_ats_keywords(jd_text: str, top_n: int = 20) -> List[Tuple[str, int]]:
    """
    Extract most important ATS keywords from job description using TF-IDF-like
    frequency counting. Returns (keyword, frequency) pairs sorted by frequency.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    # Expand with n-grams for multi-word terms
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        stop_words="english",
        max_features=500,
        token_pattern=r"\b[a-zA-Z][a-zA-Z0-9+#./]*\b",
    )
    try:
        tfidf_matrix = vectorizer.fit_transform([jd_text])
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray()[0]
        top_indices = np.argsort(scores)[::-1][:top_n]
        return [(feature_names[i], round(float(scores[i]), 4))
                for i in top_indices if scores[i] > 0]
    except Exception:
        # Fallback to simple frequency
        words = tokenize(jd_text)
        stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at",
                     "to", "for", "of", "with", "is", "are", "be", "will",
                     "you", "we", "our", "your", "their", "this", "that"}
        freq = {}
        for w in words:
            if w not in stopwords and len(w) > 2:
                freq[w] = freq.get(w, 0) + 1
        return sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_n]


# ─── Resume Strength Analyzer ─────────────────────────────────────────────────
def analyze_resume_quality(text: str, sections: dict) -> Dict[str, any]:
    """
    Rule-based quality analysis of resume.
    Checks for common resume best practices.

    Returns dict with strengths, weaknesses, and score.
    """
    strengths   = []
    weaknesses  = []
    score       = 0
    max_score   = 100

    # ── 1. Length Check ───────────────────────────────────────────────────────
    word_count = len(text.split())
    if 300 <= word_count <= 800:
        strengths.append(f"Good resume length ({word_count} words — concise and complete)")
        score += 10
    elif word_count < 300:
        weaknesses.append(f"Resume is too short ({word_count} words). Add more detail to experience/projects.")
    else:
        weaknesses.append(f"Resume may be too long ({word_count} words). Consider condensing to 1-2 pages.")
        score += 5

    # ── 2. Contact Information ────────────────────────────────────────────────
    has_email = bool(re.search(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", text, re.I))
    has_phone = bool(re.search(r"(\+?\d[\d\s\-().]{7,}\d)", text))
    has_linkedin = bool(re.search(r"linkedin\.com|linkedin", text, re.I))
    has_github   = bool(re.search(r"github\.com|github", text, re.I))

    if has_email:
        strengths.append("Email address present")
        score += 5
    else:
        weaknesses.append("No email address found — essential for contact")

    if has_phone:
        strengths.append("Phone number present")
        score += 5
    else:
        weaknesses.append("No phone number found")

    if has_linkedin:
        strengths.append("LinkedIn profile linked — boosts credibility")
        score += 5
    else:
        weaknesses.append("No LinkedIn URL — add your LinkedIn to increase visibility")

    if has_github:
        strengths.append("GitHub profile linked — great for tech roles")
        score += 5
    else:
        weaknesses.append("No GitHub profile — add it for technical roles")

    # ── 3. Section Completeness ────────────────────────────────────────────────
    essential_sections = ["education", "experience", "skills"]
    bonus_sections     = ["summary", "projects", "certifications"]

    for sec in essential_sections:
        if sec in sections and len(sections[sec]) > 50:
            strengths.append(f"Has '{sec.title()}' section")
            score += 10
        else:
            weaknesses.append(f"Missing or weak '{sec.title()}' section")

    for sec in bonus_sections:
        if sec in sections and len(sections[sec]) > 30:
            strengths.append(f"Has '{sec.title()}' section — adds value")
            score += 5

    # ── 4. Quantified Achievements ────────────────────────────────────────────
    numbers_found = re.findall(r"\b\d+[%xX]?\b|\b\d+\+\b", text)
    if len(numbers_found) >= 3:
        strengths.append(f"Good use of numbers/metrics ({len(numbers_found)} found) — quantified achievements stand out")
        score += 10
    elif len(numbers_found) == 0:
        weaknesses.append("No quantified achievements — add metrics like '↑ performance by 30%' or 'managed team of 5'")
    else:
        weaknesses.append(f"Only {len(numbers_found)} quantified achievement(s). Add more numbers to strengthen impact")
        score += 3

    # ── 5. Action Verbs ────────────────────────────────────────────────────────
    strong_verbs = [
        "led", "built", "developed", "designed", "implemented", "architected",
        "optimized", "reduced", "increased", "created", "managed", "launched",
        "delivered", "engineered", "automated", "transformed", "mentored",
        "collaborated", "deployed", "integrated", "migrated", "scaled",
    ]
    text_lower   = text.lower()
    verbs_found  = [v for v in strong_verbs if v in text_lower]

    if len(verbs_found) >= 5:
        strengths.append(f"Strong action verbs used ({', '.join(verbs_found[:5])}...)")
        score += 10
    elif len(verbs_found) >= 2:
        strengths.append(f"Some action verbs found ({', '.join(verbs_found)})")
        score += 5
    else:
        weaknesses.append("Weak or missing action verbs. Start bullet points with strong verbs: 'Led', 'Built', 'Optimized'")

    # ── 6. Skills Section Quality ─────────────────────────────────────────────
    skill_count = len(get_flat_skills(text))
    if skill_count >= 10:
        strengths.append(f"Comprehensive skills section ({skill_count} technical skills identified)")
        score += 10
    elif skill_count >= 5:
        strengths.append(f"Decent skills section ({skill_count} skills)")
        score += 5
    else:
        weaknesses.append(f"Only {skill_count} skills detected. Expand your technical skills section")

    # ── 7. Education ──────────────────────────────────────────────────────────
    degree_patterns = r"\b(b\.?tech|b\.?e\.|bachelor|master|m\.?tech|m\.?s\.|phd|mba|b\.?sc|m\.?sc)\b"
    if re.search(degree_patterns, text, re.I):
        strengths.append("Education qualification clearly mentioned")
        score += 5
    else:
        weaknesses.append("Education degree not clearly mentioned (add degree name, institution, year)")

    # Cap at 100
    score = min(score, max_score)

    return {
        "strengths":  strengths,
        "weaknesses": weaknesses,
        "quality_score": score,
    }


# ─── ATS Score Calculator ─────────────────────────────────────────────────────
def calculate_ats_score(resume_text: str, jd_text: str) -> Dict[str, any]:
    """
    ATS-style score: checks keyword presence, section names, formatting signals.
    """
    score  = 0
    report = []

    # Keyword overlap
    skill_comparison = compare_skills(resume_text, jd_text)
    kw_score = min(skill_comparison["match_pct"], 40)  # max 40 pts
    score   += kw_score
    report.append(f"Keyword Match: {skill_comparison['match_pct']:.1f}% → {kw_score:.1f}/40 pts")

    # ATS keywords from JD
    ats_kws = [kw for kw, _ in extract_ats_keywords(jd_text, top_n=15)]
    resume_lower = resume_text.lower()
    kw_hits = sum(1 for kw in ats_kws if kw in resume_lower)
    kw_pts  = min((kw_hits / max(len(ats_kws), 1)) * 30, 30)
    score  += kw_pts
    report.append(f"ATS Keyword Coverage: {kw_hits}/{len(ats_kws)} → {kw_pts:.1f}/30 pts")

    # Standard section headers
    std_headers  = ["experience", "education", "skills", "summary", "projects"]
    headers_found = sum(1 for h in std_headers if h in resume_lower)
    header_pts   = (headers_found / len(std_headers)) * 20
    score       += header_pts
    report.append(f"Standard Sections: {headers_found}/{len(std_headers)} → {header_pts:.1f}/20 pts")

    # Contact completeness
    contact_pts = 0
    if re.search(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", resume_text, re.I):
        contact_pts += 5
    if re.search(r"(\+?\d[\d\s\-().]{7,}\d)", resume_text):
        contact_pts += 5
    score += contact_pts
    report.append(f"Contact Info: {contact_pts}/10 pts")

    return {
        "ats_score":  min(round(score, 1), 100),
        "breakdown":  report,
        "ats_keywords": ats_kws,
    }


# ─── Resume Section Highlighter ───────────────────────────────────────────────
def get_section_status(sections: dict) -> List[Dict]:
    """
    Returns status of each resume section with recommendation.
    """
    checks = [
        ("summary",        "Professional Summary", "Tells recruiters who you are quickly", True),
        ("experience",     "Work Experience",      "Most important section for recruiters",  True),
        ("education",      "Education",            "Required for most positions",            True),
        ("skills",         "Technical Skills",     "Parsed by ATS systems first",           True),
        ("projects",       "Projects",             "Shows practical application of skills", False),
        ("certifications", "Certifications",       "Adds credibility to your profile",       False),
    ]

    result = []
    for key, display, tip, required in checks:
        present = key in sections and len(sections[key]) > 40
        result.append({
            "key":      key,
            "label":    display,
            "present":  present,
            "required": required,
            "tip":      tip,
            "content_preview": (sections.get(key, "")[:200] + "...") if present else "",
        })
    return result


# ─── Formatting helpers ───────────────────────────────────────────────────────
def format_skill_list(skills: set, max_display: int = 30) -> str:
    """Format skill set as comma-separated string."""
    sorted_skills = sorted(skills)[:max_display]
    return ", ".join(s.title() for s in sorted_skills)


if __name__ == "__main__":
    sample = """
    Python developer with 3 years experience in Machine Learning and FastAPI.
    Built REST APIs, deployed Docker containers on AWS. Skilled in PyTorch,
    TensorFlow, SQL, MongoDB, and React. Led a team of 4 engineers to deliver
    a 40% latency reduction in production ML pipelines.
    """
    skills = get_flat_skills(sample)
    print(f"Found {len(skills)} skills: {sorted(skills)}")
