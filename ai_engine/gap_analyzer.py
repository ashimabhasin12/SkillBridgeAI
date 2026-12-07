
import sqlite3
import json
from pathlib import Path
from knowledge_extractor import KnowledgeExtractor

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


class GapAnalyzer:

    def __init__(self):
        self.extractor = KnowledgeExtractor()

    def search_occupations(self, query):

        with sqlite3.connect(DB_PATH) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT conceptUri, preferredLabel
                FROM esco_occupations
                WHERE LOWER(preferredLabel) LIKE ?
                ORDER BY preferredLabel
                LIMIT 30
            """, (f"%{query.lower()}%",)).fetchall()

        return [dict(row) for row in rows]

    def get_required_skills(self, occupation_uri):

        with sqlite3.connect(DB_PATH) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT DISTINCT
                    s.conceptUri AS skill_uri,
                    s.preferredLabel AS skill,
                    r.relationType AS importance
                FROM occupation_skill_relations r
                JOIN esco_skills s
                    ON r.skillUri = s.conceptUri
                WHERE r.occupationUri = ?
                ORDER BY s.preferredLabel
            """, (occupation_uri,)).fetchall()

        return [dict(row) for row in rows]

    def get_course_knowledge(self, course_codes):

        courses = []

        with sqlite3.connect(DB_PATH) as conn:

            conn.row_factory = sqlite3.Row

            for code in course_codes:

                row = conn.execute("""
                    SELECT course_code,
                           course_name,
                           competencies
                    FROM university_courses
                    WHERE course_code = ?
                """, (code,)).fetchone()

                if row:
                    courses.append(dict(row))

        return courses

    def analyze(
        self,
        resume_text,
        occupation_uri,
        course_codes=None
    ):

        course_codes = course_codes or []

        resume_skills = self.extractor.extract(
            resume_text
        )

        courses = self.get_course_knowledge(
            course_codes
        )

        course_text = " ".join(
            course["competencies"] or ""
            for course in courses
        )

        academic_skills = self.extractor.extract(
            course_text
        )

        resume_ids = {
            item["skill_uri"]
            for item in resume_skills
            if item["skill_uri"]
            and not item["ambiguous"]
        }

        academic_ids = {
            item["skill_uri"]
            for item in academic_skills
            if item["skill_uri"]
            and not item["ambiguous"]
        }

        required = self.get_required_skills(
            occupation_uri
        )

        matched = []
        academic_only = []
        missing = []

        total_weight = 0
        matched_weight = 0
        academic_weight = 0

        for item in required:

            uri = item["skill_uri"]

            weight = (
                2 if item["importance"] == "essential"
                else 1
            )

            total_weight += weight

            if uri in resume_ids:

                matched.append({
                    **item,
                    "evidence": "Resume"
                })

                matched_weight += weight

            elif uri in academic_ids:

                academic_only.append({
                    **item,
                    "evidence": "University course",
                    "status": "Requires verification"
                })

                academic_weight += weight

            else:

                missing.append({
                    **item,
                    "status": "No matching evidence"
                })

        resume_score = (
            matched_weight / total_weight * 100
            if total_weight else 0
        )

        combined_score = (
            (matched_weight + academic_weight)
            / total_weight * 100
            if total_weight else 0
        )

        return {
            "occupation_uri": occupation_uri,
            "total_required_skills": len(required),
            "resume_match_score": round(resume_score, 2),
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


if __name__ == "__main__":

    analyzer = GapAnalyzer()

    occupations = analyzer.search_occupations(
        "web developer"
    )

    if not occupations:
        print("No matching occupation found.")
        raise SystemExit(1)

    print("\nAVAILABLE OCCUPATIONS")

    for index, occupation in enumerate(occupations):

        print(
            index + 1,
            occupation["preferredLabel"]
        )

    selected = occupations[0]

    print(
        "\nSelected occupation:",
        selected["preferredLabel"]
    )

    sample_resume = """
    Computing Science student with experience
    in Python, HTML, CSS, JavaScript, SQL,
    Node.js, MongoDB, software testing
    and database design.
    """

    completed_courses = [
        "COMP 2680",
        "COMP 3520",
        "COMP 3610",
        "COMP 4621"
    ]

    report = analyzer.analyze(
        sample_resume,
        selected["conceptUri"],
        completed_courses
    )

    print("\nSKILL GAP ANALYSIS")
    print("=" * 50)

    print(
        "Required skills:",
        report["total_required_skills"]
    )

    print(
        "Matched skills:",
        len(report["matched_skills"])
    )

    print(
        "Academic-only skills:",
        len(report["academic_only_skills"])
    )

    print(
        "Missing skill evidence:",
        len(report["missing_skills"])
    )

    print(
        "Resume match:",
        report["resume_match_score"],
        "%"
    )

    print(
        "Combined knowledge coverage:",
        report["combined_coverage_score"],
        "%"
    )

    print("\nMISSING SKILL EVIDENCE")

    for skill in report["missing_skills"]:

        print(
            skill["skill"],
            "|",
            skill["importance"]
        )

    output = ROOT / "results" / "sample_gap_report.json"
    output.parent.mkdir(exist_ok=True)

    with output.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nReport saved:", output)
    print("SKILL GAP ANALYSIS COMPLETE")
