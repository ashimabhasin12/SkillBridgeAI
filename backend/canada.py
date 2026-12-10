
from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel, Field

from ai_engine.canada_demand_engine import CanadaDemandEngine

router = APIRouter(
    prefix="/api/canada",
    tags=["Canadian Labour Market"]
)


class StudentSkills(BaseModel):

    skills: list[str] = Field(
        default_factory=list,
        max_length=500
    )


@router.get("/statistics")
def get_statistics():

    engine = CanadaDemandEngine()

    records = engine.get_records()

    categories = {}

    for row in records:

        category = row["category"]

        categories[category] = (
            categories.get(category, 0) + 1
        )

    return {
        "source": "LMIC Canadian Job Trends Dashboard",
        "total_records": len(records),
        "unique_competencies": len(
            engine.get_unique_competencies(
                include_certifications=True
            )
        ),
        "categories": categories,
        "reporting_days": 365,
        "filter_status": "Pending confirmation"
    }


@router.get("/skills")
def get_skills(
    category: str | None = None,
    limit: int = Query(default=20, ge=1, le=100)
):

    valid_categories = [
        "Hard Skill",
        "Software Skill",
        "Socio-Emotional Skill",
        "Certification"
    ]

    if category and category not in valid_categories:

        raise HTTPException(
            status_code=400,
            detail="Invalid competency category"
        )

    engine = CanadaDemandEngine()

    return {
        "source": "LMIC",
        "filter_status": "Pending confirmation",
        "skills": engine.get_top_skills(
            limit=limit,
            category=category
        )
    }


@router.get("/competencies")
def get_competencies(
    include_certifications: bool = False
):

    engine = CanadaDemandEngine()

    competencies = engine.get_unique_competencies(
        include_certifications=include_certifications
    )

    return {
        "total": len(competencies),
        "competencies": competencies
    }


@router.post("/analyze")
def analyze_student(request: StudentSkills):

    engine = CanadaDemandEngine()

    return engine.analyze_student(
        request.skills
    )
