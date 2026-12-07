
from gap_analyzer import GapAnalyzer
from hybrid_engine import HybridEngine
from semantic_engine import SemanticEngine


class HybridGapAnalyzer(GapAnalyzer):

    def __init__(self):

        super().__init__()

        self.hybrid = HybridEngine()

    def analyze(
        self,
        resume_text,
        occupation_uri,
        course_codes=None,
        method="hybrid"
    ):

        course_codes = course_codes or []

        required = self.get_required_skills(
            occupation_uri
        )

        required_uris = {
            item["skill_uri"]
            for item in required
        }

        courses = self.get_course_knowledge(
            course_codes
        )

        course_text = "\n".join(
            course["competencies"] or ""
            for course in courses
        )

        def extract(text):

            if not text.strip():
                return []

            if method == "knowledge":

                return [
                    item
                    for item in self.extractor.extract(text)
                    if not item.get("ambiguous")
                ]

            elif method == "semantic":

                return self.hybrid.semantic.extract(
                    text,
                    threshold=0.65
                )

            return self.hybrid.extract(
                text,
                threshold=0.65,
                allowed_uris=required_uris
            )["skills"]

        resume_skills = extract(resume_text)

        academic_skills = extract(course_text)

        resume_ids = {
            item["skill_uri"]
            for item in resume_skills
            if item.get("skill_uri")
        }

        academic_ids = {
            item["skill_uri"]
            for item in academic_skills
            if item.get("skill_uri")
        }

        matched = []
        academic_only = []
        missing = []

        total_weight = 0
        resume_weight = 0
        academic_weight = 0

        for skill in required:

            uri = skill["skill_uri"]

            weight = (
                2 if skill["importance"] == "essential"
                else 1
            )

            total_weight += weight

            if uri in resume_ids:

                matched.append({
                    **skill,
                    "evidence": "Resume"
                })

                resume_weight += weight

            elif uri in academic_ids:

                academic_only.append({
                    **skill,
                    "evidence": "University course",
                    "status": "Requires verification"
                })

                academic_weight += weight

            else:

                missing.append({
                    **skill,
                    "status": "No matching evidence"
                })

        resume_score = (
            resume_weight / total_weight * 100
            if total_weight else 0
        )

        combined_score = (
            (resume_weight + academic_weight)
            / total_weight * 100
            if total_weight else 0
        )

        return {
            "analysis_method": method,
            "occupation_uri": occupation_uri,
            "total_required_skills": len(required),
            "resume_match_score": round(
                resume_score, 2
            ),
            "combined_coverage_score": round(
                combined_score, 2
            ),
            "matched_skills": matched,
            "academic_only_skills": academic_only,
            "missing_skills": missing,
            "resume_skills": resume_skills,
            "academic_skills": academic_skills,
            "courses": courses
        }
