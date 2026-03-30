"""
parser.py — Resume text extraction module
Supports PDF (via pdfplumber) and DOCX (via python-docx)
Returns cleaned plain text ready for NLP analysis
"""

import re
import io
from pathlib import Path
from typing import Optional


# ─── PDF Parser ───────────────────────────────────────────────────────────────
def extract_text_from_pdf(file_source) -> str:
    """
    Extract text from a PDF file.

    Args:
        file_source: File path (str/Path) OR bytes/BytesIO object
                     (Streamlit uploads give BytesIO)

    Returns:
        Extracted text as a single string, pages joined by newlines
    """
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("pdfplumber not installed. Run: pip install pdfplumber")

    text_pages = []

    try:
        # Handle both file paths and in-memory bytes
        if isinstance(file_source, (str, Path)):
            pdf_context = pdfplumber.open(file_source)
        else:
            # BytesIO or raw bytes from Streamlit
            if isinstance(file_source, bytes):
                file_source = io.BytesIO(file_source)
            pdf_context = pdfplumber.open(file_source)

        with pdf_context as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text_pages.append(page_text)

        raw_text = "\n".join(text_pages)
        return _clean_text(raw_text)

    except Exception as e:
        raise ValueError(f"Failed to parse PDF: {str(e)}")


# ─── DOCX Parser ──────────────────────────────────────────────────────────────
def extract_text_from_docx(file_source) -> str:
    """
    Extract text from a DOCX file.

    Args:
        file_source: File path (str/Path) OR BytesIO

    Returns:
        Extracted text as a string
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")

    try:
        if isinstance(file_source, bytes):
            file_source = io.BytesIO(file_source)

        doc = Document(file_source)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]

        # Also extract text from tables (many resumes use table layouts)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paragraphs.append(cell.text.strip())

        raw_text = "\n".join(paragraphs)
        return _clean_text(raw_text)

    except Exception as e:
        raise ValueError(f"Failed to parse DOCX: {str(e)}")


# ─── Auto-detect and parse ─────────────────────────────────────────────────────
def parse_resume(file_source, filename: str = "") -> str:
    """
    Auto-detect file type and extract resume text.

    Args:
        file_source: File path, BytesIO, or bytes
        filename:    Original filename (used to determine type)

    Returns:
        Extracted plain text
    """
    if not filename and isinstance(file_source, (str, Path)):
        filename = str(file_source)

    fname_lower = filename.lower()

    if fname_lower.endswith(".pdf"):
        return extract_text_from_pdf(file_source)
    elif fname_lower.endswith(".docx"):
        return extract_text_from_docx(file_source)
    elif fname_lower.endswith(".doc"):
        raise ValueError("Legacy .doc format not supported. Please save as .docx or .pdf")
    elif fname_lower.endswith(".txt"):
        if isinstance(file_source, (str, Path)):
            return Path(file_source).read_text(encoding="utf-8")
        elif isinstance(file_source, bytes):
            return file_source.decode("utf-8", errors="replace")
        else:
            return file_source.read().decode("utf-8", errors="replace")
    else:
        raise ValueError(
            f"Unsupported file format: '{filename}'. "
            "Please upload a PDF, DOCX, or TXT file."
        )


# ─── Text Cleaning ────────────────────────────────────────────────────────────
def _clean_text(text: str) -> str:
    """
    Clean extracted text:
    - Remove excessive whitespace
    - Normalize line endings
    - Remove non-printable characters
    - Preserve structure (newlines between sections)
    """
    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-printable chars except newlines and tabs
    text = re.sub(r"[^\x09\x0A\x20-\x7E\u00C0-\u024F\u0900-\u097F]", " ", text)

    # Collapse multiple spaces into one (but preserve newlines)
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse more than 2 consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    text  = "\n".join(lines)

    return text.strip()


# ─── Section Detector ─────────────────────────────────────────────────────────
SECTION_HEADERS = {
    "contact":    ["contact", "phone", "email", "address", "linkedin", "github"],
    "summary":    ["summary", "objective", "profile", "about me", "career objective"],
    "education":  ["education", "academic", "qualification", "degree", "university", "college"],
    "experience": ["experience", "employment", "work history", "career history", "internship"],
    "skills":     ["skills", "technical skills", "core competencies", "technologies", "tools"],
    "projects":   ["projects", "personal projects", "academic projects", "portfolio"],
    "certifications": ["certifications", "certificates", "awards", "achievements", "licenses"],
    "publications": ["publications", "research", "papers"],
}


def extract_sections(text: str) -> dict:
    """
    Detect and split resume into logical sections.

    Returns:
        dict mapping section_name → section_text
    """
    lines = text.split("\n")
    sections = {}
    current_section = "header"
    current_lines   = []

    for line in lines:
        line_lower = line.lower().strip()
        matched_section = None

        # Check if this line is a section header
        for section_name, keywords in SECTION_HEADERS.items():
            for kw in keywords:
                # Match lines that ARE the section header (short, keyword-only)
                if (kw in line_lower and len(line_lower) < 50
                        and not line_lower.startswith("•")
                        and not line_lower.startswith("-")):
                    matched_section = section_name
                    break
            if matched_section:
                break

        if matched_section:
            # Save previous section
            if current_lines:
                sections[current_section] = "\n".join(current_lines).strip()
            current_section = matched_section
            current_lines   = [line]
        else:
            current_lines.append(line)

    # Save last section
    if current_lines:
        sections[current_section] = "\n".join(current_lines).strip()

    return sections


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_text = """
    John Doe
    john@email.com | +91-9999999999 | LinkedIn: linkedin.com/in/johndoe

    SUMMARY
    Results-driven Software Engineer with 3 years of experience in Python and ML.

    EXPERIENCE
    Software Engineer — TechCorp (2021-2024)
    • Built REST APIs using FastAPI and deployed on AWS
    • Reduced inference latency by 40% using ONNX optimization

    EDUCATION
    B.Tech Computer Science — IIT Hyderabad (2021)

    SKILLS
    Python, Machine Learning, PyTorch, SQL, Docker, AWS
    """
    sections = extract_sections(test_text)
    for s, content in sections.items():
        print(f"\n[{s.upper()}]\n{content[:100]}")
