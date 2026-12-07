
import sqlite3
from assessment_evidence import AssessmentEvidence
from pathlib import Path
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.auth import get_current_user
from recommender import RecommendationEngine


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


router = APIRouter(
    prefix="/api/hybrid",
    tags=["Hybrid AI"]
)

recommender = RecommendationEngine()
assessment_engine = AssessmentEvidence()

@lru_cache(maxsize=1)
def get_analyzer():

    from hybrid_gap_analyzer import HybridGapAnalyzer

    return HybridGapAnalyzer()


class HybridRequest(BaseModel):

    resume_text: str = Field(
        default="",
        max_length=50000
    )

    occupation_uri: str

    course_codes: list[str] = Field(
        default_factory=list
    )

    weekly_hours: int = Field(
        default=10,
        ge=1,
        le=80
    )

    method: Literal[
        "knowledge",
        "semantic",
        "hybrid"
    ] = "hybrid"


@router.post("/analyze")
def analyze(
    request: HybridRequest,
    user: dict = Depends(get_current_user)
):

    with sqlite3.connect(DB_PATH) as conn:

        occupation = conn.execute("""
            SELECT preferredLabel
            FROM esco_occupations
            WHERE conceptUri = ?
        """, (
            request.occupation_uri,
        )).fetchone()

    if occupation is None:

        raise HTTPException(
            status_code=404,
            detail="Occupation not found."
        )

    try:

        analyzer = get_analyzer()

    except Exception as error:

        print("Model initialization error:", error)

        raise HTTPException(
            status_code=503,
            detail="Semantic AI model is unavailable. "
                   "Check the server terminal."
        )

    report = analyzer.analyze(
        resume_text=request.resume_text,
        occupation_uri=request.occupation_uri,
        course_codes=request.course_codes,
        method=request.method
    )

    report["occupation_name"] = occupation[0]
        

    report["assessment_evidence"] = (
        assessment_engine.integrate(
            report,
            user["user_id"]
        )
    )

    
    

    recommendations = recommender.generate(
        report
    )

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
