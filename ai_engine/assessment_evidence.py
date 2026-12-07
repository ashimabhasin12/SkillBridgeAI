
import sqlite3
import re

from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


class AssessmentEvidence:

    def __init__(self):

        self.passing_score = 80

        self.skill_aliases = {
            "Python": [
                "python",
                "python programming"
            ],
            "JavaScript": [
                "javascript",
                "javascript programming"
            ],
            "SQL": [
                "sql",
                "structured query language"
            ],
            "Web Development": [
                "web development",
                "web programming"
            ],
            "Git": [
                "git"
            ]
        }

    def get_latest_results(self, user_id):

        with closing(
            sqlite3.connect(DB_PATH)
        ) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT *
                FROM competency_attempts
                WHERE user_id = ?
                ORDER BY attempt_id DESC
            """, (user_id,)).fetchall()

        latest = {}

        for row in rows:

            skill = row["skill_name"]

            if skill not in latest:
                latest[skill] = dict(row)

        return latest

    def find_assessment(self, skill, results):

        normalized = skill.casefold().strip()

        for category, aliases in self.skill_aliases.items():

            if normalized in aliases:
                return results.get(category)

        return None

    def integrate(self, report, user_id):

        results = self.get_latest_results(user_id)

        demonstrated = []
        needs_practice = []
        not_assessed = []

        groups = [
            ("Resume", report["matched_skills"]),
            (
                "University course",
                report["academic_only_skills"]
            ),
            (
                "No matching evidence",
                report["missing_skills"]
            )
        ]

        total_weight = 0
        assessed_weight = 0
        passed_weight = 0

        for evidence, skills in groups:

            for skill in skills:

                weight = (
                    2 if skill["importance"] == "essential"
                    else 1
                )

                total_weight += weight

                assessment = self.find_assessment(
                    skill["skill"],
                    results
                )

                item = {
                    **skill,
                    "original_evidence": evidence
                }

                if assessment is None:

                    item["assessment_status"] = (
                        "Not assessed"
                    )

                    not_assessed.append(item)
                    continue

                score = assessment["score"]

                assessed_weight += weight

                item["assessment_score"] = score
                item["assessment_date"] = (
                    assessment["created_at"]
                )

                if score >= self.passing_score:

                    item["assessment_status"] = (
                        "Conceptual knowledge demonstrated"
                    )

                    demonstrated.append(item)

                    passed_weight += weight

                else:

                    item["assessment_status"] = (
                        "Additional practice recommended"
                    )

                    needs_practice.append(item)

        return {
            "total_assessments":
                len(results),

            "passing_score":
                self.passing_score,

            "demonstrated_skills":
                demonstrated,

            "needs_practice":
                needs_practice,

            "not_assessed":
                not_assessed,

            "assessment_coverage": round(
                assessed_weight / total_weight * 100,
                2
            ) if total_weight else 0,

            "demonstrated_knowledge_coverage": round(
                passed_weight / total_weight * 100,
                2
            ) if total_weight else 0,

            "latest_assessments":
                list(results.values())
        }
