
import sys
import sqlite3
import io
from pathlib import Path
from backend.canada import router as canada_router
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from pypdf import PdfReader
from docx import Document
from backend.version2 import router as version2_router

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"

sys.path.insert(0, str(ROOT / "ai_engine"))

from gap_analyzer import GapAnalyzer
from recommender import RecommendationEngine


app = FastAPI(
    title="SkillBridge AI",
    description="Academic and Industry Competency Analysis",
    version="1.0.0"
)

analyzer = GapAnalyzer()
recommender = RecommendationEngine()


# Request models

class AnalysisRequest(BaseModel):

    resume_text: str = Field(
        default="", max_length=50000
    )

    occupation_uri: str

    course_codes: list[str] = Field(
        default_factory=list
    )

    weekly_hours: int = Field(
        default=10, ge=1, le=80
    )


class ExtractionRequest(BaseModel):

    text: str = Field(
        min_length=1, max_length=50000
    )


# Database connection

def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# 1. Backend status

@app.get("/")
def home():

    return {
        "application": "SkillBridge AI",
        "status": "Running",
        "version": "1.0.0"
    }


@app.get("/api/health")
def health():

    with get_connection() as conn:
        conn.execute("SELECT 1")

    return {
        "backend": "Connected",
        "database": "Connected",
        "knowledge_engine": "Ready"
    }


# 2. Dataset statistics

@app.get("/api/statistics")
def statistics():

    tables = {
        "employer_jobs": "employer_jobs",
        "student_profiles": "student_profiles",
        "esco_skills": "esco_skills",
        "esco_occupations": "esco_occupations",
        "occupation_relationships":
            "occupation_skill_relations",
        "university_courses":
            "university_courses"
    }

    results = {}

    with get_connection() as conn:

        for label, table in tables.items():

            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            results[label] = count

    return results


# 3. University courses

@app.get("/api/courses")
def get_courses():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT course_id,
                   course_code,
                   course_name,
                   description,
                   competencies
            FROM university_courses
            ORDER BY course_code
        """).fetchall()

    return [dict(row) for row in rows]


# 4. Occupation search

@app.get("/api/occupations")
def search_occupations(query: str = "developer"):

    return analyzer.search_occupations(query)


# 5. Occupation requirements

@app.get("/api/occupation-skills")
def occupation_skills(occupation_uri: str):

    skills = analyzer.get_required_skills(
        occupation_uri
    )

    return {
        "occupation_uri": occupation_uri,
        "total_skills": len(skills),
        "skills": skills
    }


# 6. Resume upload and text extraction

@app.post("/api/upload-resume")
def upload_resume(file: UploadFile = File(...)):

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in [".pdf", ".docx", ".txt"]:

        raise HTTPException(
            status_code=400,
            detail="Upload a PDF, DOCX or TXT file."
        )

    content = file.file.read(5 * 1024 * 1024 + 1)

    if len(content) > 5 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 5 MB."
        )

    try:

        if extension == ".pdf":

            reader = PdfReader(io.BytesIO(content))

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        elif extension == ".docx":

            document = Document(io.BytesIO(content))

            text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        else:

            text = content.decode(
                "utf-8", errors="replace"
            )

    except Exception:

        raise HTTPException(
            status_code=422,
            detail="Unable to read this document."
        )

    if not text.strip():

        raise HTTPException(
            status_code=422,
            detail="No readable text found."
        )

    return {
        "filename": filename,
        "extracted_text": text,
        "characters": len(text)
    }


# 7. Knowledge extraction

@app.post("/api/extract-skills")
def extract_skills(request: ExtractionRequest):

    skills = analyzer.extractor.extract(
        request.text
    )

    return {
        "total_skills": len(skills),
        "skills": skills
    }


# 8. Complete skill gap analysis

@app.post("/api/analyze")
def analyze_skills(request: AnalysisRequest):

    with get_connection() as conn:

        occupation = conn.execute("""
            SELECT preferredLabel
            FROM esco_occupations
            WHERE conceptUri = ?
        """, (request.occupation_uri,)).fetchone()

    if occupation is None:

        raise HTTPException(
            status_code=404,
            detail="Occupation not found."
        )

    report = analyzer.analyze(
        resume_text=request.resume_text,
        occupation_uri=request.occupation_uri,
        course_codes=request.course_codes
    )

    report["occupation_name"] = occupation[0]

    recommendations = recommender.generate(report)

    roadmap = recommender.create_roadmap(
        recommendations,
        weekly_hours=request.weekly_hours
    )

    return {
        "report": report,
        "recommendations": recommendations,
        "roadmap": roadmap,
        "total_recommendations":
            len(recommendations),
        "total_learning_weeks":
            len(roadmap)
    }


# 9. Research results

@app.get("/api/research-results")
def research_results():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT *
            FROM research_results
            ORDER BY created_at DESC
        """).fetchall()

    return [dict(row) for row in rows]
from backend.auth import router as auth_router
app.include_router(auth_router)
app.include_router(version2_router)
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "frontend"),
    name="static"
)

@app.get("/app")
def frontend_page():
    return FileResponse(
        ROOT / "frontend" / "index.html"
    )

from backend.reports import router as reports_router
app.include_router(reports_router)
from backend.university import router as university_router
app.include_router(university_router)
app.include_router(canada_router)
@app.get("/university")
def university_page():
    return FileResponse(
        ROOT / "frontend" / "university.html"
    )

from backend.employer import router as employer_router
app.include_router(employer_router)

@app.get("/employer")
def employer_page():
    return FileResponse(
        ROOT / "frontend" / "employer.html"
    )

from backend.hybrid import router as hybrid_router
app.include_router(hybrid_router)

from backend.research import router as research_router

app.include_router(research_router)

@app.get("/research")
def research_page():
    return FileResponse(
        ROOT / "frontend" / "research.html"
    )
from backend.llm import router as llm_router

app.include_router(llm_router)

from fastapi.responses import FileResponse

@app.get("/assistant")
def assistant_page():
    return FileResponse(
        ROOT / "frontend" / "assistant.html"
    )

from backend.assessments import router as assessments_router

app.include_router(assessments_router)


@app.get("/assessments")
def assessments_page():
    return FileResponse(
        ROOT / "frontend" / "assessments.html"
    )

@app.get("/canada")
def canada_page():
    return FileResponse(
        str(ROOT / "frontend" / "canada.html")
    )