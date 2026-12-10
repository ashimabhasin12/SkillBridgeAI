
import time

from .gap_analyzer_v2 import GapAnalyzerV2
from .recommender_v2 import RecommendationEngineV2
from .rag_engine_v2 import RAGEngineV2


class PersonalizedAssistantV2:

    VERSION = "2.0"

    def __init__(self):

        self.analyzer = GapAnalyzerV2()
        self.recommender = RecommendationEngineV2()
        self.rag = RAGEngineV2()

    def build_student_context(
        self,
        resume_text,
        occupation_uri,
        course_codes=None,
        use_semantic=True
    ):

        report = self.analyzer.analyze(
            resume_text=resume_text,
            occupation_uri=occupation_uri,
            course_codes=course_codes or [],
            use_semantic=use_semantic
        )

        recommendations = self.recommender.generate(
            report
        )

        return {
            "gap_report": report,
            "recommendations": recommendations
        }

    def summarize_student_context(self, context):

        report = context["gap_report"]

        recommendations = context[
            "recommendations"
        ]["recommendations"]

        lines = [
            f"Target occupation: {report['occupation']}",
            "Student-reported matched competencies:"
        ]

        for item in report["matched_skills"][:8]:

            lines.append(
                f"- {item['skill']}"
            )

        lines.append(
            "\nAcademic evidence only:"
        )

        for item in report["academic_only_skills"][:5]:

            lines.append(
                f"- {item['skill']}"
            )

        lines.append(
            "\nUnverified semantic candidates:"
        )

        for item in report["pending_verification"][:5]:

            lines.append(
                f"- {item['skill']}"
            )

        lines.append(
            "\nPriority learning and assessment actions:"
        )

        for item in recommendations[:5]:

            lines.append(
                f"- {item['skill']}: "
                f"{item['recommendation_type']}"
            )

        lines.append(
            "\nAll competency claims require "
            "appropriate verification. "
            "Missing evidence does not prove "
            "missing ability."
        )

        return "\n".join(lines)

    def answer(
        self,
        question,
        resume_text,
        occupation_uri,
        course_codes=None,
        model="qwen",
        use_semantic=True,
        use_rag=True,
        hours_per_week=10
    ):

        started = time.perf_counter()

        course_codes = course_codes or []

        context = self.build_student_context(
            resume_text=resume_text,
            occupation_uri=occupation_uri,
            course_codes=course_codes,
            use_semantic=use_semantic
        )

        report = context["gap_report"]

        recommendations = context[
            "recommendations"
        ]

        profile = self.summarize_student_context(
            context
        )

        roadmap = self.recommender.create_roadmap(
            recommendations["recommendations"][:5],
            hours_per_week=hours_per_week
        )

        result = self.rag.answer(
            question=question,
            career=report["occupation"],
            student_profile=profile,
            course_codes=course_codes,
            gap_report=report,
            occupation_uri=occupation_uri,
            model=model,
            use_rag=use_rag
        )

        return {
            **result,
            "assistant_version": self.VERSION,
            "personalized": True,
            "gap_report": report,
            "recommendations": recommendations,
            "priority_roadmap": roadmap,
            "assistant_execution_time": round(
                time.perf_counter() - started,
                4
            )
        }


if __name__ == "__main__":

    print("=" * 60)
    print("SKILLBRIDGEAI PERSONALIZED ASSISTANT V2")
    print("=" * 60)

    assistant = PersonalizedAssistantV2()

    sample_context = {
        "gap_report": {
            "occupation": "Software developer",
            "matched_skills": [
                {"skill": "Python"},
                {"skill": "JavaScript"}
            ],
            "academic_only_skills": [
                {"skill": "Database design"}
            ],
            "pending_verification": [
                {"skill": "Software testing"}
            ]
        },
        "recommendations": {
            "recommendations": [
                {
                    "skill": "Database design",
                    "recommendation_type":
                        "Apply academic knowledge"
                }
            ]
        }
    }

    summary = assistant.summarize_student_context(
        sample_context
    )

    print(summary)

    assert "Python" in summary
    assert "Database design" in summary
    assert "Software testing" in summary

    print("\nContext construction: PASSED")
    print("PERSONALIZED ASSISTANT V2 TEST COMPLETE")
