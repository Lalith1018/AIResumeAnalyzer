# 📄 AI Resume Analyzer

> **A production-quality AI-powered resume analyzer that helps job seekers optimize their resumes with NLP, skill gap analysis, and ATS scoring.**

---

## 🎯 Project Description

AI Resume Analyzer is a full-stack Python application that uses Natural Language Processing (NLP) and Machine Learning to:

1. **Parse** resumes from PDF/DOCX files
2. **Analyze** them against a target job description
3. **Score** the match using multiple NLP techniques
4. **Identify** skill gaps and missing keywords
5. **Suggest** specific improvements using AI

Built as a real-world portfolio project demonstrating: NLP, transformers, Streamlit UI development, and software engineering best practices.

---

## 🖼️ Screenshots

```
[Screenshot placeholder — Dashboard Overview]
[Screenshot placeholder — Skills Analysis Tab]
[Screenshot placeholder — AI Suggestions Tab]
[Screenshot placeholder — ATS Optimizer Tab]
```

*Run the app locally to see the full interactive interface.*

---

## ✨ Features

### Core Features
| Feature | Description |
|---------|-------------|
| 📤 Resume Upload | PDF, DOCX, or TXT file upload |
| 🔍 Text Extraction | pdfplumber for PDFs, python-docx for DOCX |
| 🧠 Semantic Similarity | sentence-transformers (BERT-based embeddings) |
| 📊 TF-IDF Matching | Keyword frequency similarity |
| 🎯 Skill Gap Analysis | 200+ skills across 12 categories |
| 📈 ATS Score | Applicant Tracking System compatibility check |
| 📄 Resume Quality Score | 8 quality dimensions evaluated |

### Advanced Features
| Feature | Description |
|---------|-------------|
| ✍️ Bullet Rewriter | AI rewrites weak bullets with action verbs |
| 🔑 Keyword Suggestions | ATS-optimized keyword recommendations |
| 📋 Section Analysis | Education, Experience, Skills quality scoring |
| 🗺️ Score Roadmap | Prioritized improvement plan |
| 📉 Visualizations | Gauges, radar charts, bar charts |
| 🤖 GPT-2 Integration | Local AI text generation (optional) |

---

## 📁 Project Structure

```
resume_analyzer/
├── app.py               # Main Streamlit web application (UI + orchestration)
├── parser.py            # PDF/DOCX text extraction and section detection
├── analyzer.py          # NLP similarity scoring (TF-IDF + embeddings)
├── utils.py             # Skill extraction, ATS scoring, quality analysis
├── ai_suggestions.py    # Bullet rewriting, keyword suggestions, tips
├── requirements.txt     # All Python dependencies
├── README.md            # This file
└── sample_data/
    ├── sample_resume.txt  # Example resume to test with
    └── sample_jd.txt      # Example job description
```

---

## 🛠️ Tech Stack

```
Language:     Python 3.10+
UI:           Streamlit 1.32
NLP:          sentence-transformers (all-MiniLM-L6-v2)
              sklearn (TF-IDF, cosine similarity)
              transformers (GPT-2 optional)
              PyTorch (backend for transformers)
Parsing:      pdfplumber (PDF)
              python-docx (DOCX)
Viz:          Plotly
Data:         Pandas, NumPy
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager
- 2GB free disk space (for ML models)

### Step-by-Step Setup

```bash
# 1. Clone or download the project
git clone https://github.com/your-username/resume-analyzer
cd resume-analyzer

# 2. Create a virtual environment (recommended)
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLP models (automatic on first run)
# sentence-transformers downloads ~90MB model on first use
# GPT-2 downloads ~500MB (only if GPT-2 toggle is enabled)

# 5. Run the application
streamlit run app.py
```

### Quick Start (one command)
```bash
pip install -r requirements.txt && streamlit run app.py
```

---

## 💻 Usage

1. **Open** `http://localhost:8501` in your browser
2. **Upload** your resume PDF/DOCX using the file uploader
3. **Paste** the target job description in the text area
4. **Click** "Analyze Resume"
5. **Explore** the 6 analysis tabs:
   - 📊 Overview → Overall score and grade
   - 🎯 Skills Analysis → Matching, missing, extra skills
   - 📈 Detailed Scores → All NLP metrics breakdown
   - 💡 AI Suggestions → Bullet rewrites and improvement tips
   - 🔍 ATS Optimizer → Keyword coverage and additions
   - 📋 Resume Sections → Section-by-section quality

---

## 📊 Evaluation Metrics

### Scoring System

| Metric | Weight | Description |
|--------|--------|-------------|
| Semantic Similarity | 40% | BERT embedding cosine similarity |
| Skill Match | 30% | Exact skill keyword overlap |
| Resume Quality | 20% | 8-point quality rubric |
| ATS Score | 10% | Keyword coverage and format |

### Grading Scale

| Grade | Score | Interpretation |
|-------|-------|----------------|
| A | 80-100 | Excellent — highly competitive candidate |
| B | 65-79 | Good — minor improvements recommended |
| C | 50-64 | Average — significant gaps to address |
| D | 35-49 | Weak — major revision needed |
| F | 0-34 | Poor — reconsider targeting this role |

### Why Multiple Metrics?

**TF-IDF alone** misses semantic meaning: "ML" ≠ "machine learning" in keyword matching.
**Embeddings alone** might miss specific skill keywords ATS systems require.
**Combined scoring** gives the most realistic picture of ATS + recruiter compatibility.

---

## 🔬 How It Works

```
Resume File (PDF/DOCX)
        ↓
   pdfplumber / python-docx
   (text extraction)
        ↓
   Section Detection
   (regex-based header matching)
        ↓
   ┌────────────────────────────────┐
   │         Analysis Engine        │
   │  ┌──────────┐ ┌─────────────┐ │
   │  │ TF-IDF   │ │  BERT Emb.  │ │
   │  │ Cosine   │ │  Similarity │ │
   │  └──────────┘ └─────────────┘ │
   │  ┌──────────┐ ┌─────────────┐ │
   │  │ Skill    │ │ ATS Keyword │ │
   │  │ Matching │ │ Coverage    │ │
   │  └──────────┘ └─────────────┘ │
   └────────────────────────────────┘
        ↓
   Combined Score (0–100)
        ↓
   AI Suggestions (GPT-2 / templates)
        ↓
   Streamlit Dashboard
```

---

## 🔮 Extending the Project

### Beginner Extensions
- [ ] Add more skills to `SKILL_DATABASE` in `utils.py`
- [ ] Add support for more file formats (ODT, RTF)
- [ ] Save analysis history to SQLite database

### Intermediate Extensions
- [ ] Integrate OpenAI GPT-4 API for better suggestions
- [ ] Add LinkedIn job scraper (BeautifulSoup/Selenium)
- [ ] Multi-resume comparison (upload 3 versions, compare scores)
- [ ] Export analysis report as PDF (ReportLab)

### Advanced Extensions
- [ ] Fine-tune a BERT model on resume-JD pairs for better similarity
- [ ] Build a job recommendation engine (ANN similarity search)
- [ ] Real-time ATS simulation with company-specific parsing rules
- [ ] Mobile app using Kivy or React Native + FastAPI backend
- [ ] Deploy on Streamlit Cloud / Hugging Face Spaces / Railway

---

## 📦 Dependencies Explained

| Library | Purpose |
|---------|---------|
| `streamlit` | Web UI framework |
| `pdfplumber` | Extract text from PDFs (table-aware) |
| `python-docx` | Extract text from Word documents |
| `sentence-transformers` | BERT-based semantic similarity |
| `scikit-learn` | TF-IDF vectorizer, cosine similarity |
| `torch` | Backend for transformers/embeddings |
| `transformers` | GPT-2 for text generation (optional) |
| `plotly` | Interactive charts and gauges |
| `pandas` | Data manipulation and display |
| `numpy` | Numerical operations |
| `nltk` | Tokenization utilities |

---

## ⚙️ Configuration

Edit `utils.py` to customize:
- `SKILL_DATABASE` — Add new skills and categories
- `SECTION_HEADERS` in `parser.py` — Customize section detection keywords
- Score weights in `analyzer.py` — Adjust relative importance of metrics

---

## 🙏 Acknowledgements

- **HuggingFace** for `sentence-transformers` and `transformers` libraries
- **Streamlit** for the amazing web framework
- **PlantVillage** (NLP community) for open-source ML tools
- **all-MiniLM-L6-v2** model creators for the efficient embedding model

---

## 📜 License

MIT License — Free to use for personal, educational, and commercial projects.

---

*Built with ❤️ using Python · NLP · Streamlit — A real-world AI portfolio project*
