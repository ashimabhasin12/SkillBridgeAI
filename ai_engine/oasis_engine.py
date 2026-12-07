
import sqlite3
import json
import re

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


class OasisEngine:

    def __init__(self):
        self.db_path = DB_PATH

    def normalize(self, text):

        return re.sub(
            r"[^a-z0-9 ]",
            " ",
            str(text).casefold()
        ).strip()

    def search_occupations(self, career, limit=5):

        query = self.normalize(career)
        tokens = set(query.split())

        if not tokens:
            return []

        with sqlite3.connect(self.db_path) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT DISTINCT
                    "Code OaSIS" AS code,
                    "OaSIS 2021 Labels" AS label
                FROM skills_oasis_2025_v1_1
                WHERE "OaSIS 2021 Labels" IS NOT NULL
            """).fetchall()

        matches = []

        for row in rows:

            label = self.normalize(row["label"])
            label_tokens = set(label.split())

            overlap = len(tokens & label_tokens)

            if not overlap:
                continue

            score = overlap / len(
                tokens | label_tokens
            )

            if query == label:
                score += 2

            elif query in label:
                score += 1

            matches.append({
                "code": row["code"],
                "occupation": row["label"],
                "relevance": round(score, 4)
            })

        matches.sort(
            key=lambda item: item["relevance"],
            reverse=True
        )

        return matches[:limit]

    def get_skill_ratings(self, code):

        with sqlite3.connect(self.db_path) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT *
                FROM skills_oasis_2025_v1_1
                WHERE "Code OaSIS" = ?
            """, (code,)).fetchall()

        if len(rows) != 1:
            return []

        row = dict(rows[0])

        excluded = {
            "Code OaSIS",
            "OaSIS 2021 Labels"
        }

        ratings = []

        for skill, rating in row.items():

            if skill in excluded:
                continue

            if isinstance(rating, (int, float)):

                ratings.append({
                    "skill": skill,
                    "rating": rating
                })

        return sorted(
            ratings,
            key=lambda item: item["rating"],
            reverse=True
        )

    def get_employment_requirements(self, code):

        with sqlite3.connect(self.db_path) as conn:

            rows = conn.execute("""
                SELECT "Employment requirement"
                FROM employment_requirements_oasis_2025_v1_0
                WHERE "OaSIS profile code" = ?
            """, (code,)).fetchall()

        return list(dict.fromkeys(
            str(row[0])
            for row in rows
            if row[0]
        ))

    def get_main_duties(self, code):

        with sqlite3.connect(self.db_path) as conn:

            rows = conn.execute("""
                SELECT "Main duties"
                FROM main_duties_oasis_2025_v1_1
                WHERE "OaSIS profile code" = ?
            """, (code,)).fetchall()

        return list(dict.fromkeys(
            str(row[0])
            for row in rows
            if row[0]
        ))

    def retrieve(self, career):

        matches = self.search_occupations(career)

        if not matches:

            return {
                "matched": False,
                "career": career,
                "source": "Canadian OaSIS",
                "message": "No occupation match found."
            }

        exact = [
            item for item in matches
            if self.normalize(item["occupation"])
            == self.normalize(career)
        ]

        if len(exact) != 1:

            return {
                "matched": False,
                "career": career,
                "source": "Canadian OaSIS",
                "candidate_occupations": matches,
                "message": "Occupation mapping requires verification."
            }

        occupation = exact[0]
        code = occupation["code"]

        if code is None:

            return {
                "matched": False,
                "message": "Missing occupational profile code."
            }

        return {
            "matched": True,
            "source": "Canadian OaSIS",
            "occupation": occupation,
            "skill_ratings": self.get_skill_ratings(code),
            "employment_requirements":
                self.get_employment_requirements(code),
            "main_duties":
                self.get_main_duties(code)
        }

    def format_context(self, context):

        if not context.get("matched"):

            return (
                "No verified Canadian occupational "
                "mapping available for this career."
            )

        lines = [
            "CANADIAN OCCUPATIONAL EVIDENCE",
            "Source: OaSIS 2025",
            "Occupation: "
            + context["occupation"]["occupation"],
            "Profile code: "
            + str(context["occupation"]["code"]),
            "\nOccupational skill ratings:"
        ]

        for i, item in enumerate(
            context["skill_ratings"][:8], start=1
        ):

            lines.append(
                f"[CA-S{i}] {item['skill']}: "
                f"{item['rating']}"
            )

        lines.append("\nEmployment requirements:")

        for i, item in enumerate(
            context["employment_requirements"][:3],
            start=1
        ):

            lines.append(
                f"[CA-R{i}] {item[:250]}"
            )

        lines.append("\nMain occupational duties:")

        for i, item in enumerate(
            context["main_duties"][:3],
            start=1
        ):

            lines.append(
                f"[CA-D{i}] {item[:250]}"
            )

        lines.append(
            "\nThese ratings describe occupations, "
            "not the student's demonstrated proficiency."
        )

        return "\n".join(lines)


if __name__ == "__main__":

    engine = OasisEngine()

    print("=" * 60)
    print("SKILLBRIDGE AI - CANADIAN KNOWLEDGE ENGINE")
    print("=" * 60)

    careers = [
        "web developer",
        "software developer",
        "data analyst",
        "database administrator",
        "ICT security administrator"
    ]

    for career in careers:

        print("\nCAREER:", career)

        context = engine.retrieve(career)

        print(json.dumps(
            context,
            indent=2,
            ensure_ascii=False
        ))

    print("\nOASIS RETRIEVAL TEST COMPLETE")
