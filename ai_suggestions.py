"""
ai_suggestions.py — AI-powered resume improvement suggestions
Uses GPT-2 (local, no API key needed) for bullet point rewriting
+ template-based suggestions for ATS optimization and action verbs
"""

import re
import random
from typing import List, Dict, Optional


# ─── Action Verb Library ──────────────────────────────────────────────────────
ACTION_VERBS_BY_ROLE = {
    "software_engineering": [
        "Architected", "Engineered", "Developed", "Built", "Implemented",
        "Deployed", "Optimized", "Refactored", "Migrated", "Designed",
        "Automated", "Integrated", "Scaled", "Maintained", "Debugged",
        "Containerized", "Orchestrated", "Shipped",
    ],
    "data_science_ml": [
        "Developed", "Trained", "Fine-tuned", "Deployed", "Optimized",
        "Analyzed", "Modeled", "Predicted", "Evaluated", "Improved",
        "Reduced", "Increased", "Discovered", "Extracted", "Visualized",
        "Automated", "Benchmarked", "Validated",
    ],
    "leadership": [
        "Led", "Managed", "Mentored", "Coordinated", "Collaborated",
        "Facilitated", "Spearheaded", "Oversaw", "Guided", "Directed",
        "Established", "Championed", "Initiated", "Streamlined",
    ],
    "general": [
        "Achieved", "Delivered", "Created", "Launched", "Produced",
        "Solved", "Resolved", "Enhanced", "Improved", "Transformed",
        "Generated", "Contributed", "Supported",
    ],
}


# ─── Bullet Point Rewriter (Template-based) ────────────────────────────────────
def rewrite_bullet_point(bullet: str, role_type: str = "software_engineering") -> str:
    """
    Rewrite a weak resume bullet point using strong action verbs + metrics.
    Uses intelligent template patterns (no API needed, works offline).
    """
    bullet = bullet.strip().lstrip("•-*► ").strip()
    if not bullet:
        return bullet

    # Get appropriate verbs
    verbs = ACTION_VERBS_BY_ROLE.get(role_type, ACTION_VERBS_BY_ROLE["general"])

    # Check if bullet already starts with a strong verb
    first_word = bullet.split()[0] if bullet.split() else ""
    all_verbs  = [v for vs in ACTION_VERBS_BY_ROLE.values() for v in vs]
    already_strong = first_word.rstrip(",").lower() in [v.lower() for v in all_verbs]

    if already_strong:
        # Just add a metric suggestion if missing
        if not re.search(r"\d+[%x]?", bullet):
            metric_hint = random.choice([
                " resulting in measurable improvement",
                " improving efficiency by X%",
                " for a team of N engineers",
                " processing N+ records daily",
            ])
            return f"• {bullet}{metric_hint}"
        return f"• {bullet}"

    # Rewrite with strong verb
    new_verb = random.choice(verbs)

    # Pattern-based transforms
    patterns = [
        # "Worked on X" → "Engineered X..."
        (r"^(worked on|worked with|helped with|assisted in|was responsible for)\s+", new_verb + " "),
        # "Responsible for X" → "Led X..."
        (r"^(responsible for|in charge of|tasked with)\s+", new_verb + " "),
        # "Did X" → verb + X
        (r"^(did|does|do|doing)\s+", new_verb + " "),
        # "Made X" → "Developed X"
        (r"^(made|created|wrote|coded)\s+", new_verb + " "),
    ]

    rewritten = bullet
    for pattern, replacement in patterns:
        if re.match(pattern, rewritten, re.I):
            rewritten = re.sub(pattern, replacement, rewritten, flags=re.I, count=1)
            break
    else:
        # Default: prepend strong verb
        rewritten = f"{new_verb} {rewritten[0].lower()}{rewritten[1:]}"

    # Capitalize first letter
    rewritten = rewritten[0].upper() + rewritten[1:]

    # Add metric suggestion if no numbers
    if not re.search(r"\d+[%x]?|\d+\+", rewritten):
        rewritten += " — quantify with specific metrics (%, count, $ value)"

    return f"• {rewritten}"


def extract_bullets_from_text(text: str) -> List[str]:
    """Extract bullet points from text."""
    lines  = text.split("\n")
    bullets = []
    for line in lines:
        line = line.strip()
        if line and (line.startswith(("•", "-", "*", "►", "▸", "◦", "–"))
                     or re.match(r"^\d+\.", line)
                     or len(line) > 30):
            bullets.append(line)
    return bullets[:15]  # limit for performance


# ─── GPT-2 Based Suggestions (Optional, local model) ─────────────────────────
_gen_model   = None
_gen_tokenizer = None


def _load_gpt2():
    """Lazy-load GPT-2 small for text generation."""
    global _gen_model, _gen_tokenizer
    if _gen_model is None:
        try:
            from transformers import GPT2LMHeadModel, GPT2Tokenizer
            import torch
            print("[AI] Loading GPT-2 model for suggestions...")
            _gen_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
            _gen_model     = GPT2LMHeadModel.from_pretrained("gpt2")
            _gen_model.eval()
            if _gen_tokenizer.pad_token is None:
                _gen_tokenizer.pad_token = _gen_tokenizer.eos_token
            print("[AI] GPT-2 loaded")
        except Exception as e:
            print(f"[AI] GPT-2 load failed: {e}. Using template-based suggestions.")
    return _gen_model, _gen_tokenizer


def generate_improved_bullet_gpt2(weak_bullet: str, max_new_tokens: int = 60) -> str:
    """
    Use GPT-2 to generate an improved version of a weak resume bullet.
    Falls back to template-based if GPT-2 unavailable.
    """
    model, tokenizer = _load_gpt2()
    if model is None:
        return rewrite_bullet_point(weak_bullet)

    try:
        import torch
        prompt = (
            f"Rewrite this weak resume bullet point into a strong, "
            f"metric-driven achievement:\n"
            f"Weak: {weak_bullet}\n"
            f"Strong:"
        )
        inputs = tokenizer(
            prompt, return_tensors="pt",
            max_length=200, truncation=True,
        )
        with torch.no_grad():
            output_ids = model.generate(
                inputs["input_ids"],
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.2,
            )
        full_output = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Extract just the "Strong:" part
        if "Strong:" in full_output:
            generated = full_output.split("Strong:")[-1].strip()
            # Take first sentence only
            first_sent = generated.split("\n")[0].split(". ")[0].strip()
            if len(first_sent) > 20:
                return f"• {first_sent}"
        return rewrite_bullet_point(weak_bullet)
    except Exception as e:
        print(f"[AI] GPT-2 generation error: {e}")
        return rewrite_bullet_point(weak_bullet)


# ─── ATS Keyword Suggestions ──────────────────────────────────────────────────
def suggest_ats_keywords(
    missing_skills: set,
    jd_text: str,
    resume_text: str,
) -> List[Dict]:
    """
    For each missing skill, suggest how to incorporate it into the resume.
    Returns list of {skill, suggestion, where_to_add} dicts.
    """
    suggestions = []

    placement_map = {
        # Skills that go in Technical Skills section
        "skills": [
            "python", "java", "javascript", "sql", "docker", "kubernetes", "aws",
            "react", "pytorch", "tensorflow", "git", "linux",
        ],
        # Skills that need experience context
        "experience": [
            "machine learning", "deep learning", "nlp", "data pipeline",
            "microservices", "ci/cd", "agile", "scrum",
        ],
        # Certifications section
        "certifications": [
            "aws certified", "google certified", "azure certified", "pmp",
        ],
    }

    for skill in list(missing_skills)[:15]:  # limit output
        skill_lower = skill.lower()

        # Determine best placement
        if any(skill_lower in skills for skills in [placement_map["certifications"]]):
            where = "Certifications section"
        elif any(skill_lower in skills for skills in [placement_map["experience"]]):
            where = "Work Experience bullet points"
        else:
            where = "Technical Skills section"

        # Craft specific suggestion
        if where == "Technical Skills section":
            suggestion = f"Add '{skill.title()}' to your Technical Skills section"
        elif where == "Work Experience bullet points":
            suggestion = f"Mention '{skill.title()}' in a work experience bullet: e.g., 'Used {skill.title()} to...'"
        else:
            suggestion = f"Consider getting '{skill.title()}' certification or mentioning it if you have it"

        suggestions.append({
            "skill":       skill,
            "suggestion":  suggestion,
            "where":       where,
            "priority":    "HIGH" if where == "Technical Skills section" else "MEDIUM",
        })

    # Sort by priority
    suggestions.sort(key=lambda x: 0 if x["priority"] == "HIGH" else 1)
    return suggestions


# ─── Section-Specific Improvement Tips ───────────────────────────────────────
def generate_section_tips(sections: dict, quality_data: dict) -> List[Dict]:
    """
    Generate specific, actionable tips for each resume section.
    """
    tips = []
    weaknesses = quality_data.get("weaknesses", [])

    # Summary section
    if "summary" not in sections:
        tips.append({
            "section": "Professional Summary",
            "priority": "HIGH",
            "tip": (
                "Add a 2-3 line professional summary at the top. "
                "Template: '[Role] with [X years] experience in [key tech/domain]. "
                "Passionate about [specialty]. Proven track record in [achievement].'"
            ),
            "example": (
                "Software Engineer with 3 years experience in Python and Machine Learning. "
                "Built production ML systems at scale serving 1M+ daily users. "
                "Seeking ML Engineer role at a data-driven organization."
            ),
        })
    else:
        tips.append({
            "section": "Professional Summary",
            "priority": "MEDIUM",
            "tip": "Ensure your summary mentions: role title, years of experience, key technology, and a standout achievement.",
            "example": "",
        })

    # Experience section
    if "experience" in sections:
        tips.append({
            "section": "Work Experience",
            "priority": "HIGH",
            "tip": (
                "Follow the STAR format: Situation → Task → Action → Result. "
                "Every bullet should ideally have a verb + action + measurable result. "
                "Example: 'Reduced API latency by 60ms (40%) by implementing Redis caching'"
            ),
            "example": "• Architected microservices migration of legacy monolith → reduced deployment time from 2hr to 15min",
        })
    else:
        tips.append({
            "section": "Work Experience",
            "priority": "CRITICAL",
            "tip": "Add work experience section. Include internships, freelance work, and part-time roles if no full-time experience.",
            "example": "",
        })

    # Skills section
    tips.append({
        "section": "Technical Skills",
        "priority": "HIGH",
        "tip": (
            "Organize skills into categories: Languages, Frameworks, Databases, Cloud, Tools. "
            "ATS systems scan this section first. Include all relevant skills from the job description."
        ),
        "example": (
            "Languages: Python, Java, SQL | Frameworks: FastAPI, React, PyTorch | "
            "Cloud: AWS (EC2, S3, Lambda) | Tools: Docker, Git, Jenkins"
        ),
    })

    # Projects
    if "projects" not in sections:
        tips.append({
            "section": "Projects",
            "priority": "MEDIUM",
            "tip": (
                "Add 2-3 relevant projects (especially for freshers). Include: "
                "project name, tech stack, your role, and measurable outcome. "
                "Link to GitHub repository."
            ),
            "example": (
                "Resume Analyzer | Python, BERT, Streamlit | github.com/you/resume-analyzer\n"
                "• Built NLP tool that scores resumes against job descriptions with 85% accuracy\n"
                "• Used sentence-transformers for semantic similarity; deployed on Streamlit Cloud"
            ),
        })

    # Certifications
    tips.append({
        "section": "Certifications",
        "priority": "LOW",
        "tip": (
            "Add relevant certifications: AWS Solutions Architect, Google ML, "
            "Coursera Deep Learning Specialization, etc. "
            "Even MOOCs boost ATS scores and show commitment to learning."
        ),
        "example": "AWS Certified Cloud Practitioner | Google Data Analytics Certificate | DeepLearning.AI TensorFlow Developer",
    })

    return tips


# ─── Complete Resume Report Generator ────────────────────────────────────────
def generate_improvement_report(
    resume_text: str,
    jd_text: str,
    analysis_result: dict,
    use_gpt2: bool = False,
) -> Dict:
    """
    Generate a complete improvement report with:
    - Rewritten bullet points
    - ATS keyword suggestions
    - Section tips
    - Score interpretation
    """
    from utils import compare_skills

    skill_data   = analysis_result["skills"]
    quality_data = analysis_result["quality"]
    sections     = {s["key"]: s.get("content_preview", "")
                   for s in analysis_result["section_status"] if s["present"]}

    # 1. Rewrite weak bullets
    bullets = extract_bullets_from_text(resume_text)
    rewritten_bullets = []
    for bullet in bullets[:8]:  # limit to 8 for performance
        if use_gpt2:
            improved = generate_improved_bullet_gpt2(bullet)
        else:
            improved = rewrite_bullet_point(bullet)
        rewritten_bullets.append({
            "original": f"• {bullet.lstrip('•-* ')}",
            "improved": improved,
        })

    # 2. ATS keyword suggestions
    ats_suggestions = suggest_ats_keywords(
        skill_data["missing"],
        jd_text,
        resume_text,
    )

    # 3. Section tips
    section_tips = generate_section_tips(sections, quality_data)

    # 4. Quick wins (most impactful, easiest changes)
    quick_wins = _get_quick_wins(analysis_result)

    # 5. Score roadmap
    current_score = analysis_result["overall_score"]
    score_roadmap = _generate_score_roadmap(current_score, analysis_result)

    return {
        "rewritten_bullets":   rewritten_bullets,
        "ats_suggestions":     ats_suggestions,
        "section_tips":        section_tips,
        "quick_wins":          quick_wins,
        "score_roadmap":       score_roadmap,
        "current_score":       current_score,
    }


def _get_quick_wins(analysis_result: dict) -> List[str]:
    """Identify the 5 highest-impact, lowest-effort improvements."""
    wins = []
    q = analysis_result["quality"]
    s = analysis_result["skills"]

    if not any("linkedin" in w.lower() for w in q.get("weaknesses", [])) is False:
        if any("linkedin" in w.lower() for w in q.get("weaknesses", [])):
            wins.append("🔗 Add LinkedIn URL — takes 30 seconds, boosts recruiter visibility")

    if any("github" in w.lower() for w in q.get("weaknesses", [])):
        wins.append("💻 Add GitHub URL — essential for tech roles")

    if any("quantified" in w.lower() or "numbers" in w.lower() or "metrics" in w.lower()
           for w in q.get("weaknesses", [])):
        wins.append("📊 Add 3 metrics to your experience (e.g., '↑30% performance', '5-member team')")

    if any("summary" in w.lower() for w in q.get("weaknesses", [])):
        wins.append("📝 Add a 2-line professional summary at the top — quick ATS win")

    if s["missing"]:
        top_missing = list(s["missing"])[:3]
        wins.append(f"🎯 Add these skills to your skills section: {', '.join(top_missing)}")

    if any("action verb" in w.lower() or "verb" in w.lower()
           for w in q.get("weaknesses", [])):
        wins.append("💪 Start all bullet points with strong action verbs: Led, Built, Optimized, Reduced")

    return wins[:5]


def _generate_score_roadmap(current_score: float, analysis_result: dict) -> List[Dict]:
    """Show what score improvements are possible with specific actions."""
    roadmap = []

    if analysis_result["skills"]["match_pct"] < 60:
        potential_gain = min((60 - analysis_result["skills"]["match_pct"]) * 0.3, 15)
        roadmap.append({
            "action":    "Add missing skills from JD to resume",
            "potential": f"+{potential_gain:.0f} points",
            "effort":    "Low",
        })

    if analysis_result["quality"]["quality_score"] < 70:
        potential_gain = min((70 - analysis_result["quality"]["quality_score"]) * 0.2, 10)
        roadmap.append({
            "action":    "Add quantified metrics to experience bullets",
            "potential": f"+{potential_gain:.0f} points",
            "effort":    "Medium",
        })

    if analysis_result["ats"]["ats_score"] < 60:
        roadmap.append({
            "action":    "Include ATS keywords from job description",
            "potential": "+8 points",
            "effort":    "Low",
        })

    if "summary" not in [s["key"] for s in analysis_result["section_status"] if s["present"]]:
        roadmap.append({
            "action":    "Add Professional Summary section",
            "potential": "+5 points",
            "effort":    "Low",
        })

    if not roadmap:
        roadmap.append({
            "action":    "Your resume is well-optimized! Fine-tune language and specificity",
            "potential": "+2-5 points",
            "effort":    "Medium",
        })

    return roadmap


if __name__ == "__main__":
    test_bullets = [
        "Worked on machine learning models for the company",
        "Was responsible for the backend API",
        "Helped with database optimization",
        "Did data analysis using Python",
    ]
    print("=== Bullet Point Rewriter Test ===\n")
    for b in test_bullets:
        improved = rewrite_bullet_point(b)
        print(f"Original: {b}")
        print(f"Improved: {improved}\n")
