
import sqlite3

from pathlib import Path
from contextlib import closing

from fastapi import APIRouter, Depends

from backend.auth import get_current_user

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"

router = APIRouter(
    prefix="/api/research",
    tags=["Research Analytics"]
)


def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    return conn


@router.get("/overview")
def research_overview(
    user: dict = Depends(get_current_user)
):

    tables = {
        "Employer advertisements": "employer_jobs",
        "Student profiles": "student_profiles",
        "ESCO competencies": "esco_skills",
        "ESCO occupations": "esco_occupations",
        "Occupation-skill relationships":
            "occupation_skill_relations",
        "Skill relationships": "skill_relations",
        "University courses": "university_courses",
        "Experimental results": "research_results"
    }

    statistics = {}

    with closing(get_connection()) as conn:

        for label, table in tables.items():

            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            statistics[label] = count

    return {
        "project": "SkillBridge AI",
        "statistics": statistics,
        "models": [
            {
                "name": "Keyword Matching",
                "type": "Traditional baseline"
            },
            {
                "name": "TF-IDF",
                "type": "Statistical baseline"
            },
            {
                "name": "Knowledge Matching",
                "type": "Knowledge-based baseline"
            },
            {
                "name": "MiniLM",
                "type": "Transformer baseline"
            },
            {
                "name": "SkillBridge Hybrid AI",
                "type": "Proposed method"
            }
        ]
    }


@router.get("/results")
def get_results(
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        rows = conn.execute("""
            SELECT *
            FROM research_results
            ORDER BY experiment_name, model_name
        """).fetchall()

    return [dict(row) for row in rows]


@router.get("/experiments")
def experiments(
    user: dict = Depends(get_current_user)
):

    return [
        {
            "id": 1,
            "name": "Skill Extraction Accuracy",
            "dataset": "SkillSpan",
            "metrics": "Precision, Recall, F1-score"
        },
        {
            "id": 2,
            "name": "Semantic Competency Matching",
            "dataset": "ESCO Benchmark",
            "metrics": "Accuracy, Recall@K, MRR"
        },
        {
            "id": 3,
            "name": "Academic-Industry Alignment",
            "dataset": "TRU, ESCO, Employer Jobs",
            "metrics": "Curriculum coverage"
        },
        {
            "id": 4,
            "name": "Student Skill Gap Detection",
            "dataset": "Student Profiles",
            "metrics": "Precision, Recall, F1-score"
        },
        {
            "id": 5,
            "name": "Recommendation Evaluation",
            "dataset": "Validated Test Cases",
            "metrics": "Relevance and completeness"
        },
        {
            "id": 6,
            "name": "System Performance",
            "dataset": "Application Tests",
            "metrics": "Execution time and reliability"
        }
    ]
