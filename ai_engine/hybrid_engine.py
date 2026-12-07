
import re
import json
import time

from pathlib import Path
from knowledge_extractor import KnowledgeExtractor
from semantic_engine import SemanticEngine

ROOT = Path(__file__).resolve().parent.parent


class HybridEngine:

    def __init__(self):

        print("Initializing SkillBridge Hybrid AI...")

        self.knowledge = KnowledgeExtractor()
        self.semantic = SemanticEngine()

        print("Hybrid AI engine ready.")


    def extract(
        self,
        text,
        threshold=0.65,
        allowed_uris=None
    ):

        started = time.perf_counter()

        knowledge_results = self.knowledge.extract(text)

        semantic_results = self.semantic.extract(
            text,
            threshold=threshold,
            top_k=3
        )

        combined = {}

        # Stage 1: Knowledge-based extraction

        for item in knowledge_results:

            if item.get("ambiguous"):
                continue

            uri = item.get("skill_uri")

            if allowed_uris is not None:
                if uri not in allowed_uris:
                    continue

            key = uri or (
                "technical:" + item["skill"].lower()
            )

            combined[key] = {
                "skill": item["skill"],
                "skill_uri": uri,
                "evidence": item["matched_text"],
                "method": "Knowledge matching",
                "semantic_similarity": None,
                "supporting_methods": ["Knowledge"]
            }

        # Stage 2: Semantic extraction

        for item in semantic_results:

            uri = item["skill_uri"]

            if allowed_uris is not None:
                if uri not in allowed_uris:
                    continue

            score = item["similarity"]

            if uri in combined:

                combined[uri]["method"] = (
                    "Hybrid matching"
                )

                combined[uri]["semantic_similarity"] = (
                    score
                )

                combined[uri]["supporting_methods"].append(
                    "MiniLM"
                )

            else:

                combined[uri] = {
                    "skill": item["skill"],
                    "skill_uri": uri,
                    "evidence": item["matched_phrase"],
                    "method": "Semantic matching",
                    "semantic_similarity": score,
                    "supporting_methods": ["MiniLM"]
                }

        results = sorted(
            combined.values(),
            key=lambda item: (
                len(item["supporting_methods"]),
                item["semantic_similarity"] or 0
            ),
            reverse=True
        )

        return {
            "total_skills": len(results),
            "knowledge_candidates":
                len(knowledge_results),
            "semantic_candidates":
                len(semantic_results),
            "hybrid_matches": sum(
                item["method"] == "Hybrid matching"
                for item in results
            ),
            "execution_time": round(
                time.perf_counter() - started, 4
            ),
            "skills": results
        }


if __name__ == "__main__":

    engine = HybridEngine()

    resume = """
    Computing Science student with experience
    in Python, JavaScript, HTML, CSS and SQL.

    Built interactive websites.
    Created relational database tables.
    Developed secure login systems.
    Created backend endpoints.
    Identified and fixed software bugs.
    Collaborated with other software developers.
    """

    results = engine.extract(resume)

    print("\nSKILLBRIDGE HYBRID AI RESULTS")
    print("=" * 60)

    for item in results["skills"]:

        print("\nSkill:", item["skill"])
        print("Method:", item["method"])
        print("Evidence:", item["evidence"])
        print(
            "Semantic similarity:",
            item["semantic_similarity"]
        )

    print("\nSUMMARY")
    print("=" * 60)

    print(
        "Knowledge candidates:",
        results["knowledge_candidates"]
    )

    print(
        "Semantic candidates:",
        results["semantic_candidates"]
    )

    print(
        "Hybrid matches:",
        results["hybrid_matches"]
    )

    print(
        "Total extracted candidates:",
        results["total_skills"]
    )

    print(
        "Execution time:",
        results["execution_time"],
        "seconds"
    )

    output = ROOT / "results" / "hybrid_results.json"

    output.parent.mkdir(exist_ok=True)

    with output.open("w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nResults saved:", output)
    print("HYBRID AI TEST COMPLETE")
