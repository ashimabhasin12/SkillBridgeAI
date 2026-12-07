
import sqlite3
import re

from pathlib import Path
from collections import Counter
from contextlib import closing

from fastapi import APIRouter, Depends, Query

from backend.auth import get_current_user
from gap_analyzer import GapAnalyzer

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"

router = APIRouter(
    prefix="/api/employer",
    tags=["Employer Analytics"]
)

analyzer = GapAnalyzer()


def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    return conn


TECHNOLOGIES = [
    "HTML", "CSS", "JavaScript", "TypeScript",
    "Python", "Java", "PHP", "C++", "C#",
    "React", "Angular", "Vue.js",
    "Node.js", "Express.js",
    "Django", "Flask", "FastAPI",
    "SQL", "MySQL", "PostgreSQL",
    "MongoDB", "SQLite",
    "Git", "GitHub",
    "Docker", "Kubernetes",
    "AWS", "Azure", "Google Cloud",
    "REST API", "GraphQL",
    "JSON", "XML", "AJAX",
    "WordPress", "Bootstrap",
    "Software Testing", "Agile",
    "Scrum", "DevOps", "CI/CD",
    "Machine Learning",
    "Artificial Intelligence",
    "Web Development",
    "Database Design",
    "Cybersecurity",
    "Communication",
    "Teamwork",
    "Problem Solving"
]


PATTERNS = {
    skill: re.compile(
        r"(?<!\w)" +
        re.escape(skill) +
        r"(?!\w)",
        re.IGNORECASE
    )
    for skill in TECHNOLOGIES
}


def extract_technologies(text):

    return [
        skill
        for skill, pattern in PATTERNS.items()
        if pattern.search(text)
    ]


@router.get("/overview")
def overview(
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        jobs = conn.execute("""
            SELECT COUNT(*)
            FROM employer_jobs
        """).fetchone()[0]

        titles = conn.execute("""
            SELECT COUNT(DISTINCT job_title)
            FROM employer_jobs
        """).fetchone()[0]

        occupations = conn.execute("""
            SELECT COUNT(*)
            FROM esco_occupations
        """).fetchone()[0]

    return {
        "total_job_advertisements": jobs,
        "unique_job_titles": titles,
        "total_occupations": occupations,
        "tracked_technologies": len(TECHNOLOGIES)
    }


@router.get("/jobs")
def search_jobs(
    query: str = "",
    limit: int = Query(default=30, ge=1, le=100),
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        rows = conn.execute("""
            SELECT
                job_title,
                job_advertisement,
                required_skills
            FROM employer_jobs
            WHERE LOWER(job_title) LIKE ?
            LIMIT ?
        """, (
            f"%{query.lower()}%",
            limit
        )).fetchall()

    return [dict(row) for row in rows]


@router.get("/skill-demand")
def skill_demand(
    query: str = "",
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        rows = conn.execute("""
            SELECT required_skills,
                   job_advertisement
            FROM employer_jobs
            WHERE LOWER(job_title) LIKE ?
        """, (
            f"%{query.lower()}%",
        )).fetchall()

    counter = Counter()

    for row in rows:

        text = (
            str(row["required_skills"] or "")
            + " " +
            str(row["job_advertisement"] or "")
        )

        skills = extract_technologies(text)

        counter.update(set(skills))

    total_jobs = len(rows)

    results = []

    for skill, count in counter.most_common():

        percentage = (
            count / total_jobs * 100
            if total_jobs else 0
        )

        results.append({
            "skill": skill,
            "advertisements": count,
            "demand_percentage": round(
                percentage, 2
            )
        })

    return {
        "query": query,
        "total_jobs_analyzed": total_jobs,
        "skills": results
    }


@router.get("/academic-industry-gap")
def academic_industry_gap(
    query: str = "",
    user: dict = Depends(get_current_user)
):

    demand = skill_demand(query, user)

    with closing(get_connection()) as conn:

        courses = conn.execute("""
            SELECT course_code,
                   course_name,
                   competencies
            FROM university_courses
        """).fetchall()

    academic_mapping = {}

    for course in courses:

        skills = extract_technologies(
            course["competencies"] or ""
        )

        for skill in skills:

            academic_mapping.setdefault(
                skill, []
            ).append({
                "course_code":
                    course["course_code"],
                "course_name":
                    course["course_name"]
            })

    covered = []
    gaps = []

    for item in demand["skills"]:

        skill = item["skill"]

        if skill in academic_mapping:

            covered.append({
                **item,
                "supporting_courses":
                    academic_mapping[skill]
            })

        else:

            gaps.append({
                **item,
                "supporting_courses": []
            })

    total_mentions = sum(
        item["advertisements"]
        for item in demand["skills"]
    )

    covered_mentions = sum(
        item["advertisements"]
        for item in covered
    )

    coverage = (
        covered_mentions / total_mentions * 100
        if total_mentions else 0
    )

    return {
        "total_jobs_analyzed":
            demand["total_jobs_analyzed"],
        "academic_coverage":
            round(coverage, 2),
        "covered_skills": covered,
        "potential_gaps": gaps
    }
