"""
analyzer.py — Core NLP analysis engine
Handles:
  - Resume-JD similarity scoring (TF-IDF + sentence embeddings)
  - Combined weighted scoring
  - Section-level analysis
  - Embedding caching for performance
"""

import re
import warnings
from typing import Dict, List, Optional, Tuple
import numpy as np

warnings.filterwarnings("ignore")


# ─── TF-IDF Similarity ────────────────────────────────────────────────────────
def tfidf_similarity(text1: str, text2: str) -> float:
    """
    Compute cosine similarity between two texts using TF-IDF vectors.
    Fast, no GPU required, works offline.

    Returns: float in [0, 1]
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=10000,
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(sim)
    except Exception as e:
        print(f"[TF-IDF] Error: {e}")
        return 0.0


# ─── Sentence Embedding Similarity ────────────────────────────────────────────
_embedding_model = None  # Lazy-loaded singleton


def _get_embedding_model():
    """Lazy load sentence-transformers model (cached after first call)."""
    global _embedding_model
    if _embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            # all-MiniLM-L6-v2: fast (80ms/query), accurate, 22MB
            _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
            print("[Analyzer] Sentence transformer model loaded")
        except ImportError:
            print("[Analyzer] sentence-transformers not available, using TF-IDF only")
        except Exception as e:
            print(f"[Analyzer] Model load error: {e}")
    return _embedding_model


def embedding_similarity(text1: str, text2: str) -> float:
    """
    Compute semantic similarity using sentence-transformers embeddings.
    Captures meaning even with different vocabulary (e.g., 'ML' vs 'machine learning').

    Returns: float in [0, 1]
    """
    model = _get_embedding_model()
    if model is None:
        return tfidf_similarity(text1, text2)

    try:
        from sklearn.metrics.pairwise import cosine_similarity

        # Truncate to avoid token limit issues
        t1 = text1[:3000]
        t2 = text2[:3000]

        embeddings = model.encode([t1, t2], show_progress_bar=False)
        sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return float(np.clip(sim, 0, 1))
    except Exception as e:
        print(f"[Embedding] Error: {e}, falling back to TF-IDF")
        return tfidf_similarity(text1, text2)


# ─── Combined Similarity Score ─────────────────────────────────────────────────
def compute_similarity_score(
    resume_text: str,
    jd_text: str,
    use_embeddings: bool = True,
) -> Dict[str, float]:
    """
    Compute multi-method similarity score between resume and job description.

    Weights:
        - TF-IDF cosine similarity:   30%
        - Semantic embedding score:   40%
        - Skill overlap:              30%

    Returns:
        {
            "tfidf_score":     float (0-100),
            "embedding_score": float (0-100),
            "skill_score":     float (0-100),
            "combined_score":  float (0-100),   ← main score to display
            "grade":           str (A/B/C/D/F),
            "interpretation":  str
        }
    """
    from utils import compare_skills

    # 1. TF-IDF
    tfidf_raw   = tfidf_similarity(resume_text, jd_text)
    tfidf_score = round(tfidf_raw * 100, 1)

    # 2. Semantic embeddings
    if use_embeddings:
        emb_raw   = embedding_similarity(resume_text, jd_text)
        emb_score = round(emb_raw * 100, 1)
    else:
        emb_score = tfidf_score  # fallback

    # 3. Skill overlap
    skill_data  = compare_skills(resume_text, jd_text)
    skill_score = round(skill_data["match_pct"], 1)

    # 4. Weighted combine
    if use_embeddings:
        combined = (tfidf_score * 0.30) + (emb_score * 0.40) + (skill_score * 0.30)
    else:
        combined = (tfidf_score * 0.50) + (skill_score * 0.50)

    combined = round(min(combined, 100), 1)

    # 5. Grade
    if combined >= 80:
        grade = "A"
        interpretation = "Excellent match! Your resume is highly aligned with this job."
    elif combined >= 65:
        grade = "B"
        interpretation = "Good match. A few targeted improvements will make you a top candidate."
    elif combined >= 50:
        grade = "C"
        interpretation = "Moderate match. Significant gaps exist — tailor your resume to this role."
    elif combined >= 35:
        grade = "D"
        interpretation = "Weak match. Major skills are missing. Consider upskilling or targeting different roles."
    else:
        grade = "F"
        interpretation = "Poor match. Your resume needs substantial revision for this position."

    return {
        "tfidf_score":     tfidf_score,
        "embedding_score": emb_score,
        "skill_score":     skill_score,
        "combined_score":  combined,
        "grade":           grade,
        "interpretation":  interpretation,
    }


# ─── Section-level Analysis ───────────────────────────────────────────────────
def analyze_experience_section(experience_text: str) -> Dict:
    """
    Analyze the experience section for quality signals:
    - Company names, job titles, durations
    - Quantified achievements
    - Action verb usage
    """
    if not experience_text:
        return {"score": 0, "feedback": ["No experience section found"]}

    feedback = []
    score    = 0

    # Count bullet points / responsibilities
    bullets = re.findall(r"[•\-\*►▸◦].*", experience_text)
    if len(bullets) >= 3:
        feedback.append(f"✅ Good number of responsibilities listed ({len(bullets)} bullet points)")
        score += 25
    elif len(bullets) > 0:
        feedback.append(f"⚠️ Only {len(bullets)} bullet points — add more detail to each role")
        score += 10
    else:
        feedback.append("⚠️ No bullet points detected — use bullets to list achievements")

    # Quantified metrics
    metrics = re.findall(r"\d+[%x]?|\d+\s*(million|billion|thousand|users|clients|projects)", experience_text, re.I)
    if len(metrics) >= 2:
        feedback.append(f"✅ Quantified achievements present ({len(metrics)} metrics found)")
        score += 25
    else:
        feedback.append("⚠️ Add quantified metrics: 'Improved performance by 40%', 'Managed team of 8'")

    # Date ranges
    dates = re.findall(
        r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d{4}"
        r"|\b(20\d\d|19\d\d)\b",
        experience_text, re.I
    )
    if len(dates) >= 2:
        feedback.append("✅ Employment dates clearly mentioned")
        score += 25
    else:
        feedback.append("⚠️ Add employment date ranges (e.g., 'Jan 2022 – Present')")

    # Company names / job titles (heuristic: capitalized noun phrases)
    proper_nouns = re.findall(r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\b", experience_text)
    if len(proper_nouns) >= 3:
        feedback.append("✅ Job titles and company names appear to be present")
        score += 25

    return {"score": min(score, 100), "feedback": feedback}


def analyze_education_section(education_text: str) -> Dict:
    """Analyze education section quality."""
    if not education_text:
        return {"score": 0, "feedback": ["No education section found"]}

    feedback = []
    score    = 0

    degree_pattern = r"\b(b\.?tech|b\.?e\.?|b\.?sc|bachelor|master|m\.?tech|m\.?s\.?|phd|mba|m\.?sc)\b"
    if re.search(degree_pattern, education_text, re.I):
        feedback.append("✅ Degree qualification mentioned")
        score += 35

    if re.search(r"\b(university|college|institute|iit|nit|bits|vit|anna|osmania)\b", education_text, re.I):
        feedback.append("✅ Institution name present")
        score += 30

    if re.search(r"\b(20\d\d|19\d\d)\b", education_text):
        feedback.append("✅ Graduation year mentioned")
        score += 20

    if re.search(r"\b(gpa|cgpa|percentage|%|grade|honours?|distinction)\b", education_text, re.I):
        feedback.append("✅ Academic performance/GPA mentioned")
        score += 15

    if score == 0:
        feedback.append("⚠️ Education section needs: Degree name, Institution, Year, GPA/Percentage")

    return {"score": min(score, 100), "feedback": feedback}


# ─── Keyword Density Analysis ─────────────────────────────────────────────────
def keyword_density_analysis(resume_text: str, jd_text: str) -> Dict:
    """
    Find JD keywords missing from resume and their importance.
    """
    from utils import extract_ats_keywords

    ats_keywords = extract_ats_keywords(jd_text, top_n=25)
    resume_lower = resume_text.lower()

    present  = []
    missing  = []

    for kw, score in ats_keywords:
        if kw.lower() in resume_lower:
            present.append((kw, score))
        else:
            missing.append((kw, score))

    coverage = len(present) / max(len(ats_keywords), 1) * 100

    return {
        "present_keywords":  present,
        "missing_keywords":  missing,
        "coverage_pct":      round(coverage, 1),
        "total_jd_keywords": len(ats_keywords),
    }


# ─── Full Analysis Pipeline ───────────────────────────────────────────────────
def run_full_analysis(
    resume_text: str,
    jd_text: str,
    sections: dict,
    use_embeddings: bool = True,
) -> Dict:
    """
    Run all analysis and return consolidated result dict.
    This is the main entry point called by app.py.
    """
    from utils import (
        compare_skills,
        analyze_resume_quality,
        calculate_ats_score,
        get_section_status,
        extract_skills,
    )

    # 1. Similarity scores
    similarity = compute_similarity_score(resume_text, jd_text, use_embeddings)

    # 2. Skill comparison
    skills = compare_skills(resume_text, jd_text)

    # 3. Resume quality
    quality = analyze_resume_quality(resume_text, sections)

    # 4. ATS score
    ats = calculate_ats_score(resume_text, jd_text)

    # 5. Section analysis
    exp_analysis = analyze_experience_section(sections.get("experience", ""))
    edu_analysis = analyze_education_section(sections.get("education", ""))

    # 6. Section status
    section_status = get_section_status(sections)

    # 7. Keyword density
    kw_density = keyword_density_analysis(resume_text, jd_text)

    # 8. Categorized skills
    resume_skills_by_cat = extract_skills(resume_text)
    jd_skills_by_cat     = extract_skills(jd_text)

    # 9. Overall composite score
    overall = round(
        similarity["combined_score"] * 0.40 +
        skills["match_pct"]           * 0.30 +
        quality["quality_score"]      * 0.20 +
        ats["ats_score"]              * 0.10,
        1
    )

    return {
        "overall_score":        overall,
        "similarity":           similarity,
        "skills":               skills,
        "quality":              quality,
        "ats":                  ats,
        "experience_analysis":  exp_analysis,
        "education_analysis":   edu_analysis,
        "section_status":       section_status,
        "keyword_density":      kw_density,
        "resume_skills_by_cat": resume_skills_by_cat,
        "jd_skills_by_cat":     jd_skills_by_cat,
    }


if __name__ == "__main__":
    resume = """
    Jane Smith | jane@email.com | +91-9876543210 | github.com/janesmith

    SUMMARY
    Machine Learning Engineer with 3 years building production ML systems.

    EXPERIENCE
    ML Engineer — DataTech (2021–2024)
    • Built NLP pipeline processing 1M+ documents/day using PyTorch and BERT
    • Reduced model inference time by 45% via ONNX optimization
    • Deployed models on AWS using Docker and Kubernetes

    EDUCATION
    B.Tech Computer Science — IIT Hyderabad (2021) | CGPA 8.9/10

    SKILLS
    Python, PyTorch, TensorFlow, scikit-learn, SQL, PostgreSQL, Docker, AWS, Git
    """

    jd = """
    We are looking for a Machine Learning Engineer with:
    - 2+ years experience with PyTorch or TensorFlow
    - NLP expertise (BERT, transformers)
    - Strong Python skills
    - Experience with cloud deployment (AWS/GCP)
    - SQL and data pipeline knowledge
    - Docker and Kubernetes experience
    """

    from parser import extract_sections
    sections = extract_sections(resume)
    result   = run_full_analysis(resume, jd, sections)

    print(f"Overall Score:    {result['overall_score']}")
    print(f"Similarity Score: {result['similarity']['combined_score']}")
    print(f"Skill Match:      {result['skills']['match_pct']}%")
    print(f"Quality Score:    {result['quality']['quality_score']}")
    print(f"Missing Skills:   {result['skills']['missing']}")
