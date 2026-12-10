
from functools import lru_cache
from threading import Lock

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai_engine.gap_analyzer_v2 import GapAnalyzerV2
from ai_engine.recommender_v2 import RecommendationEngineV2
from ai_engine.personalized_assistant_v2 import PersonalizedAssistantV2
from ai_engine.practical_assessment_v2 import PracticalAssessmentV2
from ai_engine.rag_engine_v2 import RAGEngineV2


router = APIRouter(
    prefix="/api/v2",
    tags=["SkillBridgeAI Version 2"]
)

engine_lock = Lock()


@lru_cache(maxsize=1)
def get_analyzer():
    return GapAnalyzerV2()


@lru_cache(maxsize=1)
def get_recommender():
    return RecommendationEngineV2()


@lru_cache(maxsize=1)
def get_assistant():
    return PersonalizedAssistantV2()


@lru_cache(maxsize=1)
def get_rag():
    return RAGEngineV2()


@lru_cache(maxsize=1)
def get_assessment():
    return PracticalAssessmentV2()


class AnalysisRequest(BaseModel):

    resume_text: str = Field(
        default="", max_length=20000
    )

    occupation_uri: str = Field(
        min_length=1, max_length=500
    )

    course_codes: list[str] = Field(
        default_factory=list,
        max_length=50
    )

    use_semantic: bool = True

    hours_per_week: int = Field(
        default=10, ge=1, le=40
    )


class AssistantRequest(AnalysisRequest):

    question: str = Field(
        min_length=1, max_length=1200
    )

    model: str = "qwen"

    use_rag: bool = True


class RetrievalRequest(BaseModel):

    question: str = Field(
        min_length=1, max_length=1200
    )

    career: str = Field(
        min_length=1, max_length=200
    )

    occupation_uri: str | None = None

    course_codes: list[str] = Field(
        default_factory=list,
        max_length=50
    )


class AssessmentRequest(BaseModel):

    skill: str = Field(
        min_length=1, max_length=100
    )

    answer: str = Field(
        min_length=1, max_length=1000
    )


@router.get("/status")
def version_status():

    return {
        "version": "2.0",
        "project": "SkillBridgeAI",
        "status": "API available",
        "modules": {
            "competency_matching": True,
            "gap_analysis": True,
            "recommendations": True,
            "personalized_assistant": True,
            "knowledge_retrieval": True,
            "practical_assessments": True
        },
        "demand_weighting_enabled": False,
        "official_curriculum_verified": False,
        "validation_status": "Pending end-to-end testing"
    }


@router.post("/analyze")
def analyze(request: AnalysisRequest):

    try:

        with engine_lock:

            report = get_analyzer().analyze(
                resume_text=request.resume_text,
                occupation_uri=request.occupation_uri,
                course_codes=request.course_codes,
                use_semantic=request.use_semantic
            )

            recommendations = (
                get_recommender().generate(report)
            )

            roadmap = (
                get_recommender().create_roadmap(
                    recommendations[
                        "recommendations"
                    ][:10],
                    hours_per_week=request.hours_per_week
                )
            )

        return {
            "version": "2.0",
            "gap_report": report,
            "recommendations": recommendations,
            "priority_roadmap": roadmap
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error


@router.post("/retrieve")
def retrieve(request: RetrievalRequest):

    try:

        with engine_lock:

            engine = get_rag()

            context = engine.retrieve_context(
                question=request.question,
                career=request.career,
                occupation_uri=request.occupation_uri,
                course_codes=request.course_codes
            )

            evidence = engine.format_context(
                context
            )

        return {
            "version": "2.0",
            "context": context,
            "formatted_evidence": evidence
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error


@router.post("/assistant")
def personalized_assistant(
    request: AssistantRequest
):

    if request.model not in {
        "qwen", "llama", "gemma"
    }:

        raise HTTPException(
            status_code=400,
            detail="Unsupported model."
        )

    try:

        with engine_lock:

            result = get_assistant().answer(
                question=request.question,
                resume_text=request.resume_text,
                occupation_uri=request.occupation_uri,
                course_codes=request.course_codes,
                model=request.model,
                use_semantic=request.use_semantic,
                use_rag=request.use_rag,
                hours_per_week=request.hours_per_week
            )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error


@router.get("/assessments")
def assessment_tasks():

    return {
        "version": "2.0",
        "tasks": get_assessment().get_tasks()
    }


@router.post("/assessments/submit")
def submit_assessment(
    request: AssessmentRequest
):

    # SQL execution remains disabled at the API
    # boundary until stronger isolation is added.

    if request.skill.strip().casefold() == "sql":

        raise HTTPException(
            status_code=403,
            detail="SQL assessment requires isolated execution."
        )

    try:

        return get_assessment().evaluate(
            skill=request.skill,
            answer=request.answer
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error
