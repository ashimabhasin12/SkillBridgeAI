
import sqlite3

from pathlib import Path
from contextlib import closing
from fastapi import APIRouter, HTTPException, Depends

from backend.auth import get_current_user
from gap_analyzer import GapAnalyzer

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"

router = APIRouter(
    prefix="/api/university",
    tags=["University Analytics"]
)

analyzer = GapAnalyzer()


def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    return conn


@router.get("/overview")
def overview(
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        courses = conn.execute("""
            SELECT *
            FROM university_courses
            ORDER BY course_code
        """).fetchall()

        jobs = conn.execute("""
            SELECT COUNT(*)
            FROM employer_jobs
        """).fetchone()[0]

        skills = conn.execute("""
            SELECT COUNT(*)
            FROM esco_skills
        """).fetchone()[0]

    return {
        "university": "Thompson Rivers University",
        "total_courses": len(courses),
        "total_job_advertisements": jobs,
        "total_esco_skills": skills,
        "courses": [dict(row) for row in courses]
    }


@router.get("/curriculum-analysis")
def curriculum_analysis(
    occupation_uri: str,
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        occupation = conn.execute("""
            SELECT preferredLabel
            FROM esco_occupations
            WHERE conceptUri = ?
        """, (occupation_uri,)).fetchone()

        courses = conn.execute("""
            SELECT course_code,
                   course_name,
                   competencies
            FROM university_courses
        """).fetchall()

    if occupation is None:

        raise HTTPException(
            status_code=404,
            detail="Occupation not found."
        )

    required_skills = analyzer.get_required_skills(
        occupation_uri
    )

    skill_to_courses = {}

    for course in courses:

        extracted = analyzer.extractor.extract(
            course["competencies"] or ""
        )

        for skill in extracted:

            uri = skill["skill_uri"]

            if not uri or skill["ambiguous"]:
                continue

            skill_to_courses.setdefault(
                uri, []
            ).append({
                "course_code": course["course_code"],
                "course_name": course["course_name"]
            })

    covered = []
    uncovered = []

    for skill in required_skills:

        uri = skill["skill_uri"]

        if uri in skill_to_courses:

            covered.append({
                **skill,
                "supporting_courses":
                    skill_to_courses[uri]
            })

        else:

            uncovered.append(skill)

    essential = [
        skill for skill in required_skills
        if skill["importance"] == "essential"
    ]

    covered_essential = [
        skill for skill in covered
        if skill["importance"] == "essential"
    ]

    coverage = (
        len(covered) / len(required_skills) * 100
        if required_skills else 0
    )

    essential_coverage = (
        len(covered_essential) / len(essential) * 100
        if essential else 0
    )

    return {
        "occupation": occupation[0],
        "total_courses": len(courses),
        "total_required_skills": len(required_skills),
        "covered_count": len(covered),
        "uncovered_count": len(uncovered),
        "curriculum_coverage": round(coverage, 2),
        "essential_coverage":
            round(essential_coverage, 2),
        "covered_skills": covered,
        "uncovered_skills": uncovered
    }


@router.get("/job-demand")
def job_demand(
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        rows = conn.execute("""
            SELECT
                job_title,
                COUNT(*) AS advertisements
            FROM employer_jobs
            WHERE job_title IS NOT NULL
            GROUP BY job_title
            ORDER BY advertisements DESC
            LIMIT 15
        """).fetchall()

    return [dict(row) for row in rows]
