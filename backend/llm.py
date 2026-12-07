
import sys

from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from llm_engine import LLMEngine
from rag_engine import CanadianRAGEngine
from backend.auth import get_current_user


router = APIRouter(
    prefix="/api/llm",
    tags=["Generative AI"]
)

llm = LLMEngine()
rag = CanadianRAGEngine()
generation_lock = Lock()


# 1. Request model

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    career: str = Field(
        default="software developer",
        max_length=150
    )

    student_profile: str = Field(
        default="",
        max_length=5000
    )

    course_codes: list[str] = Field(
        default_factory=list,
        max_length=30
    )

    occupation_uri: str | None = None

    model: Literal[
        "qwen", "llama", "gemma"
    ] = "qwen"

    use_rag: bool = True

    mode: Literal[
        "career",
        "roadmap",
        "tutor",
        "practice",
        "interview"
    ] = "career"


# 2. Available LLMs

@router.get("/models")
def get_models(
    user=Depends(get_current_user)
):

    try:

        installed = llm.installed_models()

        return {
            "models": [
                {
                    **model,
                    "available":
                        model["name"] in installed
                }
                for model in llm.available_models()
            ]
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail="Local Ollama service unavailable."
        ) from error


# 3. Supported assistant modes

MODE_INSTRUCTIONS = {

    "career": (
        "Provide personalized career guidance "
        "and explain priority competency gaps."
    ),

    "roadmap": (
        "Create a structured learning roadmap "
        "with milestones, practical activities "
        "and estimated study requirements."
    ),

    "tutor": (
        "Explain the requested concept in simple "
        "language, with examples and a short "
        "knowledge-check question."
    ),

    "practice": (
        "Generate practical exercises appropriate "
        "for the student's reported knowledge. "
        "Include expected outcomes and hints."
    ),

    "interview": (
        "Generate realistic interview questions "
        "for the selected career. Include guidance "
        "on what a strong answer should demonstrate."
    )
}


# 4. Main AI assistant endpoint

@router.post("/chat")
def chat(
    request: ChatRequest,
    user=Depends(get_current_user)
):

    question = (
        MODE_INSTRUCTIONS[request.mode]
        + "\n\nStudent request:\n"
        + request.question
    )

    acquired = generation_lock.acquire(
        blocking=False
    )

    if not acquired:

        raise HTTPException(
            status_code=429,
            detail="Another AI request is running."
        )

    try:

        result = rag.answer(
            question=question,
            career=request.career,
            student_profile=request.student_profile,
            course_codes=request.course_codes,
            occupation_uri=request.occupation_uri,
            model=request.model,
            use_rag=request.use_rag
        )

        if not result.get("success"):

            raise HTTPException(
                status_code=503,
                detail="Local model generation failed."
            )

        return {
            "success": True,
            "mode": request.mode,
            "model": request.model,
            "model_name": result["model_name"],
            "rag_enabled": request.use_rag,
            "response": result["response"],
            "execution_time":
                result["execution_time"],
            "total_execution_time":
                result["total_execution_time"],
            "input_tokens":
                result.get("input_tokens", 0),
            "output_tokens":
                result.get("output_tokens", 0),
            "tokens_per_second":
                result.get("tokens_per_second", 0),
            "done_reason":
                result.get("done_reason"),
            "sources":
                result.get("retrieved_context", {})
        }

    finally:

        generation_lock.release()


# 5. Knowledge retrieval preview

@router.post("/retrieve")
def retrieve_knowledge(
    request: ChatRequest,
    user=Depends(get_current_user)
):

    context = rag.retrieve_context(
        question=request.question,
        career=request.career,
        course_codes=request.course_codes,
        occupation_uri=request.occupation_uri
    )

    return {
        "success": True,
        "context": context,
        "formatted_context":
            rag.format_context(context)
    }


# 6. Assistant capabilities

@router.get("/capabilities")
def get_capabilities(
    user=Depends(get_current_user)
):

    return {
        "name": "SkillBridge AI Assistant",
        "models": llm.available_models(),
        "rag_supported": True,
        "local_inference": True,
        "modes": MODE_INSTRUCTIONS,
        "knowledge_sources": [
            "ESCO occupational competencies",
            "University curriculum mappings",
            "Historical employer advertisements",
            "Student-provided competency profiles"
        ]
    }
