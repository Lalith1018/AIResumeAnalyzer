"""
app.py — AI Resume Analyzer | Streamlit Web Application
A production-quality resume analysis tool for job seekers

Features:
  - PDF/DOCX resume upload
  - Job description input
  - NLP similarity scoring
  - Skill gap analysis
  - AI-powered improvement suggestions
  - ATS optimization score
  - Interactive visualizations
"""

import sys
import os
import io
import traceback
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# ─── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "AI Resume Analyzer — Built with Python, Transformers & Streamlit",
    },
)

# ─── CSS Styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Main theme ── */
:root {
    --primary: #2563eb;
    --success: #16a34a;
    --warning: #d97706;
    --danger:  #dc2626;
    --bg-card: #f8fafc;
}

/* ── Score card ── */
.score-card {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
    color: white;
    padding: 24px;
    border-radius: 16px;
    text-align: center;
    box-shadow: 0 8px 25px rgba(37,99,235,0.3);
}
.score-number {
    font-size: 4rem;
    font-weight: 800;
    line-height: 1;
}
.score-grade {
    font-size: 1.5rem;
    opacity: 0.9;
    margin-top: 4px;
}
.score-label {
    font-size: 0.9rem;
    opacity: 0.75;
    margin-top: 8px;
}

/* ── Metric boxes ── */
.metric-box {
    background: var(--bg-card);
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}
.metric-value { font-size: 1.8rem; font-weight: 700; }
.metric-label { font-size: 0.8rem; color: #64748b; margin-top: 4px; }

/* ── Skill chips ── */
.skill-chip-match {
    display: inline-block;
    background: #dcfce7;
    color: #15803d;
    border: 1px solid #86efac;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.82rem;
    margin: 3px;
    font-weight: 500;
}
.skill-chip-missing {
    display: inline-block;
    background: #fee2e2;
    color: #dc2626;
    border: 1px solid #fca5a5;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.82rem;
    margin: 3px;
    font-weight: 500;
}
.skill-chip-extra {
    display: inline-block;
    background: #dbeafe;
    color: #1d4ed8;
    border: 1px solid #93c5fd;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.82rem;
    margin: 3px;
    font-weight: 500;
}

/* ── Section status badges ── */
.badge-present {
    background: #dcfce7; color: #15803d;
    padding: 2px 10px; border-radius: 12px;
    font-size: 0.78rem; font-weight: 600;
}
.badge-missing {
    background: #fee2e2; color: #dc2626;
    padding: 2px 10px; border-radius: 12px;
    font-size: 0.78rem; font-weight: 600;
}

/* ── Before/After bullet comparison ── */
.bullet-original {
    background: #fff7ed;
    border-left: 3px solid #f97316;
    padding: 8px 12px;
    border-radius: 0 8px 8px 0;
    font-size: 0.9rem;
    margin-bottom: 4px;
}
.bullet-improved {
    background: #f0fdf4;
    border-left: 3px solid #22c55e;
    padding: 8px 12px;
    border-radius: 0 8px 8px 0;
    font-size: 0.9rem;
}

/* ── Tip cards ── */
.tip-card {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 10px;
    padding: 14px;
    margin: 8px 0;
}
.tip-card-high {
    border-left: 4px solid #dc2626;
    background: #fef2f2;
}
.tip-card-medium {
    border-left: 4px solid #d97706;
    background: #fffbeb;
}
.tip-card-low {
    border-left: 4px solid #16a34a;
    background: #f0fdf4;
}

/* ── Section headers ── */
.section-header {
    font-size: 1.2rem;
    font-weight: 700;
    color: #1e293b;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 6px;
    margin: 20px 0 12px 0;
}

/* ── Sidebar ── */
.sidebar-info {
    background: #f1f5f9;
    border-radius: 8px;
    padding: 12px;
    font-size: 0.85rem;
    color: #475569;
}

/* ── Quick win cards ── */
.quick-win {
    background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
    border: 1px solid #86efac;
    border-radius: 10px;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# ─── Helper: Gauge Chart ──────────────────────────────────────────────────────
def make_gauge(value: float, title: str, color_thresholds=None) -> go.Figure:
    """Create a Plotly gauge chart for score visualization."""
    if color_thresholds is None:
        color_thresholds = [
            [0,  0.35, "#ef4444"],
            [0.35, 0.5,  "#f97316"],
            [0.5,  0.65, "#eab308"],
            [0.65, 0.8,  "#22c55e"],
            [0.8,  1.0,  "#16a34a"],
        ]

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = value,
        title = {"text": title, "font": {"size": 14, "color": "#475569"}},
        number= {"suffix": "%", "font": {"size": 28, "color": "#1e293b"}},
        gauge = {
            "axis":       {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
            "bar":        {"color": "#2563eb", "thickness": 0.3},
            "bgcolor":    "white",
            "borderwidth": 2,
            "bordercolor": "#e2e8f0",
            "steps":      [
                {"range": [0, 35],   "color": "#fee2e2"},
                {"range": [35, 50],  "color": "#ffedd5"},
                {"range": [50, 65],  "color": "#fef9c3"},
                {"range": [65, 80],  "color": "#dcfce7"},
                {"range": [80, 100], "color": "#bbf7d0"},
            ],
            "threshold":  {
                "line":  {"color": "#2563eb", "width": 4},
                "thickness": 0.75,
                "value": value,
            },
        },
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig


def make_radar_chart(categories: list, resume_values: list, title: str = "Skills Radar") -> go.Figure:
    """Create a radar/spider chart comparing resume vs JD skills."""
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r     = resume_values + [resume_values[0]],
        theta = categories + [categories[0]],
        fill  = "toself",
        name  = "Your Resume",
        line  = {"color": "#2563eb", "width": 2},
        fillcolor = "rgba(37,99,235,0.2)",
    ))
    fig.update_layout(
        polar = {
            "radialaxis": {
                "visible": True, "range": [0, 100],
                "tickfont": {"size": 9}, "gridcolor": "#e2e8f0",
            },
            "angularaxis": {"tickfont": {"size": 10}},
        },
        showlegend = True,
        title      = {"text": title, "font": {"size": 14}},
        height     = 320,
        margin     = dict(l=60, r=60, t=50, b=30),
        paper_bgcolor = "white",
    )
    return fig


def make_bar_chart(labels: list, values: list, title: str, color: str = "#2563eb") -> go.Figure:
    """Horizontal bar chart."""
    fig = go.Figure(go.Bar(
        y           = labels[::-1],
        x           = values[::-1],
        orientation = "h",
        marker_color = color,
        text        = [f"{v:.1f}%" for v in values[::-1]],
        textposition = "auto",
    ))
    fig.update_layout(
        title  = {"text": title, "font": {"size": 14}},
        height = max(200, len(labels) * 35 + 80),
        margin = dict(l=150, r=30, t=40, b=30),
        xaxis  = {"range": [0, 100], "gridcolor": "#e2e8f0"},
        yaxis  = {"tickfont": {"size": 11}},
        paper_bgcolor = "white",
        plot_bgcolor  = "#f8fafc",
    )
    return fig


# ─── Skill Chips HTML ─────────────────────────────────────────────────────────
def render_skill_chips(skills: set, chip_type: str = "match") -> str:
    if not skills:
        return "<i style='color:#94a3b8'>None found</i>"
    html = ""
    for s in sorted(skills)[:30]:
        html += f'<span class="skill-chip-{chip_type}">{s.title()}</span>'
    if len(skills) > 30:
        html += f'<span class="skill-chip-extra">+{len(skills)-30} more</span>'
    return html


# ─── Cached Analysis ──────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def cached_analysis(resume_text: str, jd_text: str, use_embeddings: bool):
    """Cache analysis results to avoid re-running on every widget interaction."""
    from parser import extract_sections
    from analyzer import run_full_analysis
    sections = extract_sections(resume_text)
    return run_full_analysis(resume_text, jd_text, sections, use_embeddings), sections


@st.cache_data(show_spinner=False)
def cached_suggestions(resume_text: str, jd_text: str, analysis_result_hash: str):
    """Cache AI suggestions."""
    from ai_suggestions import generate_improvement_report
    # Deserialize — use a workaround since dicts aren't hashable
    return None  # Will be called directly


# ─── Sidebar ──────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        use_embeddings = st.toggle(
            "🧠 Semantic Embeddings",
            value=True,
            help="Uses sentence-transformers for deeper meaning-based matching. Slightly slower but more accurate.",
        )

        use_gpt2 = st.toggle(
            "🤖 GPT-2 Bullet Rewriter",
            value=False,
            help="Use GPT-2 to rewrite bullet points. Downloads ~500MB model on first use.",
        )

        st.markdown("---")
        st.markdown("### 📊 Scoring Weights")
        st.markdown("""
        <div class="sidebar-info">
        <b>Overall Score = </b><br>
        • 40% — NLP Similarity<br>
        • 30% — Skill Match<br>
        • 20% — Resume Quality<br>
        • 10% — ATS Score
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📁 Supported Formats")
        st.markdown("""
        <div class="sidebar-info">
        ✅ PDF (.pdf)<br>
        ✅ Word Document (.docx)<br>
        ✅ Plain Text (.txt)<br>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 💡 Tips")
        with st.expander("How to get the best results"):
            st.markdown("""
            1. **Upload a clean PDF** — avoid scanned images
            2. **Paste the full JD** — including requirements and nice-to-haves
            3. **Target score ≥ 65** for a competitive application
            4. **Act on missing skills** — add them if you genuinely have them
            5. **Use suggested keywords** — but only if accurate
            """)

        st.markdown("---")
        st.caption("Built with Python · Transformers · Streamlit")

    return use_embeddings, use_gpt2


# ─── Main App ─────────────────────────────────────────────────────────────────
def main():
    use_embeddings, use_gpt2 = render_sidebar()

    # ── App Header ─────────────────────────────────────────────────────────────
    col_title, col_badge = st.columns([3, 1])
    with col_title:
        st.markdown("""
        <h1 style='margin-bottom:4px; color:#1e293b;'>
            📄 AI Resume Analyzer
        </h1>
        <p style='color:#64748b; font-size:1.05rem; margin-top:0;'>
            Upload your resume · Paste job description · Get AI-powered insights in seconds
        </p>
        """, unsafe_allow_html=True)
    with col_badge:
        st.markdown("<br>", unsafe_allow_html=True)
        st.success("🟢 Ready")

    st.markdown("---")

    # ── Input Section ──────────────────────────────────────────────────────────
    col_upload, col_jd = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown("### 📤 Upload Resume")
        uploaded_file = st.file_uploader(
            "Drag & drop your resume here",
            type=["pdf", "docx", "txt"],
            help="PDF, DOCX, or TXT format. Max 10MB.",
            label_visibility="collapsed",
        )

        if uploaded_file:
            st.success(f"✅ Uploaded: **{uploaded_file.name}** ({uploaded_file.size/1024:.1f} KB)")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Or paste resume text directly:**")
        manual_resume = st.text_area(
            "Paste resume text",
            height=180,
            placeholder="Paste your resume text here if you don't have a file...",
            label_visibility="collapsed",
        )

    with col_jd:
        st.markdown("### 💼 Job Description")
        jd_text_input = st.text_area(
            "Paste the full job description",
            height=320,
            placeholder=(
                "Paste the complete job description here...\n\n"
                "Include:\n"
                "• Required skills and technologies\n"
                "• Responsibilities\n"
                "• Qualifications\n"
                "• Nice-to-haves"
            ),
            label_visibility="collapsed",
        )

    # ── Sample Data Button ────────────────────────────────────────────────────
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 3])
    with col_btn1:
        load_sample = st.button("📝 Load Sample Data", use_container_width=True)
    with col_btn2:
        analyze_btn = st.button("🔍 **Analyze Resume**", type="primary", use_container_width=True)

    if load_sample:
        st.session_state["sample_loaded"] = True
        st.rerun()

    # ── Load sample data if requested ─────────────────────────────────────────
    if st.session_state.get("sample_loaded"):
        sample_resume, sample_jd = load_sample_data()
        st.info("📝 Sample data loaded. Click **Analyze Resume** to see results.")
        resume_source = sample_resume
        jd_source     = sample_jd
    else:
        resume_source = None
        jd_source     = jd_text_input

    st.markdown("---")

    # ── Analysis ──────────────────────────────────────────────────────────────
    resume_text = ""

    if uploaded_file and not st.session_state.get("sample_loaded"):
        try:
            from parser import parse_resume
            file_bytes  = uploaded_file.read()
            resume_text = parse_resume(file_bytes, uploaded_file.name)
        except Exception as e:
            st.error(f"❌ Failed to parse resume: {str(e)}")
    elif manual_resume.strip() and not st.session_state.get("sample_loaded"):
        resume_text = manual_resume
    elif st.session_state.get("sample_loaded"):
        resume_text = resume_source or ""
        jd_text_input = jd_source or ""

    if analyze_btn or st.session_state.get("sample_loaded"):
        final_resume = resume_text or (resume_source or "")
        final_jd     = jd_text_input or (jd_source or "")

        if not final_resume.strip():
            st.warning("⚠️ Please upload a resume file or paste resume text.")
            return
        if not final_jd.strip():
            st.warning("⚠️ Please paste a job description.")
            return

        # Run analysis with progress
        with st.spinner("🧠 Analyzing resume... This may take 10-20 seconds on first run"):
            try:
                result, sections = cached_analysis(
                    final_resume, final_jd, use_embeddings
                )
            except Exception as e:
                st.error(f"❌ Analysis error: {str(e)}")
                with st.expander("Error details"):
                    st.code(traceback.format_exc())
                return

        render_results(result, sections, final_resume, final_jd, use_gpt2)


# ─── Results Dashboard ────────────────────────────────────────────────────────
def render_results(result: dict, sections: dict, resume_text: str, jd_text: str, use_gpt2: bool):
    """Render the complete analysis results dashboard."""

    overall = result["overall_score"]
    sim     = result["similarity"]
    skills  = result["skills"]
    quality = result["quality"]
    ats     = result["ats"]

    # ── Tab layout ─────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "📊 Overview",
        "🎯 Skills Analysis",
        "📈 Detailed Scores",
        "💡 AI Suggestions",
        "🔍 ATS Optimizer",
        "📋 Resume Sections",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1: OVERVIEW
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[0]:
        # Main score display
        col_score, col_interp = st.columns([1, 2])

        with col_score:
            grade_colors = {"A": "#16a34a", "B": "#22c55e", "C": "#eab308",
                            "D": "#f97316", "F": "#ef4444"}
            grade = sim["grade"]
            color = grade_colors.get(grade, "#2563eb")

            st.markdown(f"""
            <div class="score-card">
                <div class="score-number">{overall:.0f}</div>
                <div class="score-grade">Grade: {grade}</div>
                <div class="score-label">Overall Match Score / 100</div>
            </div>
            """, unsafe_allow_html=True)

        with col_interp:
            st.markdown("### Your Result")
            st.markdown(f"**{sim['interpretation']}**")
            st.markdown("<br>", unsafe_allow_html=True)

            # Sub-scores as progress bars
            score_items = [
                ("🧠 Semantic Similarity", sim["embedding_score"]),
                ("📝 TF-IDF Match",        sim["tfidf_score"]),
                ("🛠️ Skill Overlap",       skills["match_pct"]),
                ("⚙️ ATS Score",           ats["ats_score"]),
                ("📄 Resume Quality",      quality["quality_score"]),
            ]
            for label, val in score_items:
                col_lbl, col_bar, col_num = st.columns([2.5, 4, 1])
                with col_lbl:
                    st.markdown(f"<small>{label}</small>", unsafe_allow_html=True)
                with col_bar:
                    st.progress(min(int(val), 100) / 100)
                with col_num:
                    st.markdown(f"<small><b>{val:.0f}</b></small>", unsafe_allow_html=True)

        st.markdown("---")

        # 4-metric summary row
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("🎯 Skills Matched",  f"{len(skills['matching'])}",
                      delta=f"of {len(skills['jd_skills'])} required")
        with m2:
            st.metric("❌ Skills Missing",  f"{len(skills['missing'])}",
                      delta="to add" if skills["missing"] else "None missing",
                      delta_color="inverse")
        with m3:
            st.metric("📊 Resume Quality", f"{quality['quality_score']}/100")
        with m4:
            st.metric("🤖 ATS Score",      f"{ats['ats_score']}/100")

        st.markdown("---")

        # Gauge charts row
        g1, g2, g3 = st.columns(3)
        with g1:
            st.plotly_chart(make_gauge(sim["embedding_score"], "Semantic Match"),
                           use_container_width=True)
        with g2:
            st.plotly_chart(make_gauge(skills["match_pct"], "Skill Match"),
                           use_container_width=True)
        with g3:
            st.plotly_chart(make_gauge(ats["ats_score"], "ATS Score"),
                           use_container_width=True)

        # Strengths & Weaknesses
        col_str, col_weak = st.columns(2)

        with col_str:
            st.markdown("### ✅ Strengths")
            if quality["strengths"]:
                for s in quality["strengths"]:
                    st.markdown(f"✅ {s}")
            else:
                st.info("No significant strengths detected")

        with col_weak:
            st.markdown("### ⚠️ Areas to Improve")
            if quality["weaknesses"]:
                for w in quality["weaknesses"]:
                    st.markdown(f"⚠️ {w}")
            else:
                st.success("No major weaknesses detected!")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2: SKILLS ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[1]:
        st.markdown("### 🎯 Skill Gap Analysis")

        # Skill match overview
        total_jd = len(skills["jd_skills"])
        matched  = len(skills["matching"])
        missing  = len(skills["missing"])

        fig_pie = go.Figure(go.Pie(
            labels=["Matched", "Missing"],
            values=[matched, missing],
            hole=0.5,
            marker_colors=["#22c55e", "#ef4444"],
            textinfo="label+percent",
            textfont_size=13,
        ))
        fig_pie.update_layout(
            title   = f"Skill Coverage ({matched}/{total_jd} JD skills found in resume)",
            height  = 280,
            margin  = dict(l=20, r=20, t=50, b=20),
            legend  = {"x": 0.8, "y": 0.5},
            paper_bgcolor = "white",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        # Skill chips
        col_match, col_miss, col_extra = st.columns(3)

        with col_match:
            st.markdown("#### ✅ Matching Skills")
            st.markdown(
                render_skill_chips(skills["matching"], "match"),
                unsafe_allow_html=True
            )

        with col_miss:
            st.markdown("#### ❌ Missing Skills")
            st.markdown(
                render_skill_chips(skills["missing"], "missing"),
                unsafe_allow_html=True
            )
            if skills["missing"]:
                st.caption("Add these to your resume if you have them")

        with col_extra:
            st.markdown("#### 🔵 Additional Skills")
            st.markdown(
                render_skill_chips(skills["extra"], "extra"),
                unsafe_allow_html=True
            )
            st.caption("Skills in your resume not mentioned in JD")

        st.markdown("---")

        # Skills by category
        st.markdown("### 📂 Skills by Category")
        resume_cats = result.get("resume_skills_by_cat", {})
        jd_cats     = result.get("jd_skills_by_cat", {})

        all_cats = sorted(set(list(resume_cats.keys()) + list(jd_cats.keys())))

        if all_cats:
            cat_labels = []
            cat_resume = []
            cat_jd     = []
            for cat in all_cats:
                r_skills = set(s.lower() for s in resume_cats.get(cat, []))
                j_skills = set(s.lower() for s in jd_cats.get(cat, []))
                if r_skills or j_skills:
                    overlap  = len(r_skills & j_skills)
                    total_j  = len(j_skills)
                    pct = (overlap / total_j * 100) if total_j > 0 else (100 if r_skills else 0)
                    cat_labels.append(cat.replace("_", " ").title())
                    cat_resume.append(pct)

            if cat_labels:
                fig_cat = make_bar_chart(
                    cat_labels, cat_resume,
                    "Skill Coverage by Category (%)",
                    "#2563eb"
                )
                st.plotly_chart(fig_cat, use_container_width=True)

        # Radar chart
        st.markdown("### 🕸️ Skill Radar")
        radar_cats  = ["Programming", "Web/Backend", "Databases", "Cloud/DevOps",
                       "ML/AI", "Tools/Practices"]
        radar_keys  = ["programming_languages", "web_backend", "databases",
                       "cloud_devops", "machine_learning", "tools_practices"]
        radar_vals  = []
        for rk in radar_keys:
            r = set(s.lower() for s in resume_cats.get(rk, []))
            j = set(s.lower() for s in jd_cats.get(rk, []))
            if j:
                v = len(r & j) / len(j) * 100
            elif r:
                v = min(len(r) * 20, 100)
            else:
                v = 0
            radar_vals.append(round(v, 1))

        st.plotly_chart(
            make_radar_chart(radar_cats, radar_vals, "Resume vs JD — Skill Coverage Radar"),
            use_container_width=True
        )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3: DETAILED SCORES
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[2]:
        st.markdown("### 📈 Score Breakdown")

        # Score comparison table
        score_data = {
            "Method":      ["Semantic (BERT)", "TF-IDF",  "Skill Overlap",
                            "Resume Quality", "ATS Score", "**Overall**"],
            "Score":       [sim["embedding_score"], sim["tfidf_score"],
                            skills["match_pct"], quality["quality_score"],
                            ats["ats_score"], result["overall_score"]],
            "Weight":      ["40%", "30% (in similarity)", "30% (in similarity)",
                            "20% (in overall)", "10% (in overall)", "100%"],
            "What it measures": [
                "Semantic meaning match using sentence-transformers",
                "Keyword frequency overlap between resume and JD",
                "Technical skills present in resume vs required in JD",
                "Resume completeness, formatting, best practices",
                "ATS keyword coverage and parsability",
                "Weighted combination of all metrics",
            ],
        }
        df = pd.DataFrame(score_data)
        st.dataframe(
            df.style.background_gradient(subset=["Score"], cmap="RdYlGn", vmin=0, vmax=100),
            use_container_width=True, hide_index=True,
        )

        st.markdown("---")

        # Experience section analysis
        col_exp, col_edu = st.columns(2)
        with col_exp:
            st.markdown("### 💼 Experience Section")
            exp = result["experience_analysis"]
            st.metric("Experience Score", f"{exp['score']}/100")
            for fb in exp.get("feedback", []):
                st.markdown(fb)

        with col_edu:
            st.markdown("### 🎓 Education Section")
            edu = result["education_analysis"]
            st.metric("Education Score", f"{edu['score']}/100")
            for fb in edu.get("feedback", []):
                st.markdown(fb)

        # ATS breakdown
        st.markdown("---")
        st.markdown("### 🤖 ATS Score Breakdown")
        for line in ats.get("breakdown", []):
            st.markdown(f"• {line}")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4: AI SUGGESTIONS
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[3]:
        st.markdown("### 💡 AI-Powered Improvement Suggestions")

        with st.spinner("Generating personalized suggestions..."):
            from ai_suggestions import generate_improvement_report
            suggestions = generate_improvement_report(
                resume_text, jd_text, result, use_gpt2
            )

        # Quick wins
        st.markdown("#### ⚡ Quick Wins (Highest Impact, Lowest Effort)")
        for win in suggestions.get("quick_wins", []):
            st.markdown(f'<div class="quick-win">{win}</div>', unsafe_allow_html=True)

        st.markdown("---")

        # Score roadmap
        st.markdown("#### 🗺️ Score Improvement Roadmap")
        roadmap_df = pd.DataFrame(suggestions.get("score_roadmap", []))
        if not roadmap_df.empty:
            st.dataframe(roadmap_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # Rewritten bullets
        st.markdown("#### ✍️ Bullet Point Rewriter")
        st.caption("AI has rewritten your weak bullet points using strong action verbs and metric patterns")

        for item in suggestions.get("rewritten_bullets", []):
            orig = item.get("original", "")
            impr = item.get("improved", "")
            if orig and impr and orig.strip() != impr.strip():
                col_o, col_i = st.columns(2)
                with col_o:
                    st.markdown(f'<div class="bullet-original">🔴 <b>Original</b><br>{orig}</div>',
                               unsafe_allow_html=True)
                with col_i:
                    st.markdown(f'<div class="bullet-improved">🟢 <b>Improved</b><br>{impr}</div>',
                               unsafe_allow_html=True)
                st.markdown("")

        st.markdown("---")

        # Section tips
        st.markdown("#### 📌 Section-by-Section Tips")
        priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        section_tips   = sorted(
            suggestions.get("section_tips", []),
            key=lambda x: priority_order.get(x.get("priority", "LOW"), 3)
        )

        for tip in section_tips:
            priority = tip.get("priority", "LOW")
            css_class = {
                "CRITICAL": "tip-card-high",
                "HIGH":     "tip-card-high",
                "MEDIUM":   "tip-card-medium",
                "LOW":      "tip-card-low",
            }.get(priority, "tip-card")

            icon = {"CRITICAL": "🚨", "HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(priority, "ℹ️")

            with st.expander(f"{icon} **{tip['section']}** — Priority: {priority}"):
                st.markdown(tip["tip"])
                if tip.get("example"):
                    st.code(tip["example"], language=None)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5: ATS OPTIMIZER
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[4]:
        st.markdown("### 🔍 ATS Keyword Optimizer")
        st.caption("Applicant Tracking Systems (ATS) scan resumes for specific keywords before a human ever sees them.")

        kw_data = result["keyword_density"]
        st.metric(
            "Keyword Coverage",
            f"{kw_data['coverage_pct']:.1f}%",
            delta=f"{len(kw_data['present_keywords'])}/{kw_data['total_jd_keywords']} keywords present"
        )

        col_present, col_missing = st.columns(2)

        with col_present:
            st.markdown("#### ✅ Keywords Found in Resume")
            if kw_data["present_keywords"]:
                df_p = pd.DataFrame(kw_data["present_keywords"], columns=["Keyword", "Importance"])
                df_p["Importance"] = df_p["Importance"].round(4)
                st.dataframe(df_p, use_container_width=True, hide_index=True, height=300)
            else:
                st.warning("No ATS keywords matched")

        with col_missing:
            st.markdown("#### ❌ Missing ATS Keywords")
            if kw_data["missing_keywords"]:
                df_m = pd.DataFrame(kw_data["missing_keywords"], columns=["Keyword", "Importance"])
                df_m["Importance"] = df_m["Importance"].round(4)
                st.dataframe(
                    df_m.style.background_gradient(subset=["Importance"], cmap="Reds"),
                    use_container_width=True, hide_index=True, height=300,
                )
                st.caption("⬆️ Higher importance = more frequently required in the job description")
            else:
                st.success("All major ATS keywords are covered!")

        st.markdown("---")
        st.markdown("#### 🎯 Keyword Addition Suggestions")

        from ai_suggestions import suggest_ats_keywords
        ats_suggestions = suggest_ats_keywords(
            skills["missing"], jd_text, resume_text
        )

        for sug in ats_suggestions[:10]:
            priority_color = "#dc2626" if sug["priority"] == "HIGH" else "#d97706"
            st.markdown(
                f"**[{sug['priority']}]** `{sug['skill'].title()}` → {sug['suggestion']} "
                f"*(Add to: {sug['where']})*"
            )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 6: RESUME SECTIONS
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[5]:
        st.markdown("### 📋 Resume Section Analysis")

        section_status = result["section_status"]

        # Visual section checklist
        cols = st.columns(3)
        for i, sec in enumerate(section_status):
            with cols[i % 3]:
                present  = sec["present"]
                required = sec["required"]
                badge    = '<span class="badge-present">✓ FOUND</span>' if present else \
                           '<span class="badge-missing">✗ MISSING</span>'
                req_tag  = "⭐ Required" if required else "📌 Optional"

                st.markdown(f"""
                <div style="background:#f8fafc; border:1px solid #e2e8f0;
                            border-radius:10px; padding:14px; margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <b>{sec['label']}</b> {badge}
                    </div>
                    <div style="font-size:0.8rem; color:#64748b; margin-top:6px;">
                        {req_tag} — {sec['tip']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🔬 Extracted Section Content")

        for sec_name, content in sections.items():
            if content and len(content) > 30:
                with st.expander(f"📌 {sec_name.replace('_', ' ').title()} section"):
                    st.text(content[:500] + ("..." if len(content) > 500 else ""))

        # Extracted text viewer
        st.markdown("---")
        st.markdown("### 📄 Parsed Resume Text")
        with st.expander("View full extracted text"):
            st.text_area(
                "Extracted text",
                value=resume_text,
                height=300,
                disabled=True,
                label_visibility="collapsed",
            )


# ─── Sample Data ──────────────────────────────────────────────────────────────
def load_sample_data():
    sample_resume = """
Jane Smith
jane.smith@email.com | +91-9876543210 | LinkedIn: linkedin.com/in/janesmith

SUMMARY
Software Engineer with 3 years experience building scalable web applications and
data pipelines. Strong background in Python, REST APIs, and cloud deployment.
Looking to leverage ML skills in a data-focused engineering role.

EXPERIENCE
Software Engineer — TechStartup Pvt Ltd, Hyderabad (Jan 2021 – Present)
• Built RESTful APIs using Python FastAPI serving 500K+ daily requests
• Reduced database query latency by 60% through PostgreSQL query optimization
• Implemented CI/CD pipeline using GitHub Actions and Docker — cut deployment time from 2hr to 15min
• Collaborated with 4-person team using Agile/Scrum methodology

Junior Developer Intern — DataCorp Solutions (Jun 2020 – Dec 2020)
• Worked on data scraping and cleaning pipelines using Python and BeautifulSoup
• Created dashboards using Pandas and Matplotlib for business analytics

EDUCATION
B.Tech Computer Science — JNTU Hyderabad (2016–2020) | CGPA: 8.4/10

SKILLS
Python, FastAPI, Django, JavaScript, React, SQL, PostgreSQL, MongoDB
Docker, AWS (EC2, S3, Lambda), Git, GitHub Actions, Linux
Machine Learning basics, Pandas, NumPy, Scikit-learn, Matplotlib

PROJECTS
Resume Analyzer — Python, BERT, Streamlit (2024)
• Built NLP-based tool that matches resumes to job descriptions
• Deployed on Streamlit Cloud with 200+ daily users

Weather Prediction ML Model — Python, Scikit-learn (2023)
• Trained Random Forest model achieving 89% accuracy on weather dataset

CERTIFICATIONS
• AWS Certified Cloud Practitioner (2023)
• Google Data Analytics Certificate — Coursera (2022)
"""

    sample_jd = """
Machine Learning Engineer — DataTech Solutions

We are looking for a talented Machine Learning Engineer to join our AI team.

REQUIRED SKILLS:
• 2+ years of Python experience
• Strong foundation in Machine Learning (supervised, unsupervised)
• Experience with PyTorch or TensorFlow
• NLP experience (BERT, transformers, text classification)
• SQL and database management (PostgreSQL preferred)
• Cloud platform experience (AWS or GCP)
• Docker and containerization
• Git and version control
• REST API development

NICE TO HAVE:
• MLOps and model deployment experience (MLflow, Kubeflow)
• Kubernetes
• Experience with large language models (LLMs)
• Data engineering (Apache Spark, Kafka, Airflow)
• Computer Vision

RESPONSIBILITIES:
• Train, fine-tune and deploy ML models at scale
• Build robust data pipelines for model training
• Collaborate with product team to understand requirements
• Monitor model performance and implement improvements
• Write clean, well-documented Python code

QUALIFICATIONS:
• B.Tech/B.E in Computer Science, Data Science, or related field
• Strong problem-solving and communication skills
• Agile/Scrum experience preferred
"""
    return sample_resume, sample_jd


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
