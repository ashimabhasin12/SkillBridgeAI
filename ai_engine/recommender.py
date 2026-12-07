
import json
import sqlite3
from pathlib import Path
from urllib.parse import quote_plus

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


class RecommendationEngine:

    def __init__(self):

        self.resources = {
            "javascript": "https://developer.mozilla.org/en-US/docs/Web/JavaScript",
            "html": "https://developer.mozilla.org/en-US/docs/Web/HTML",
            "css": "https://developer.mozilla.org/en-US/docs/Web/CSS",
            "python": "https://docs.python.org/3/tutorial/",
            "react": "https://react.dev/learn",
            "docker": "https://docs.docker.com/get-started/",
            "node.js": "https://nodejs.org/en/learn",
            "git": "https://git-scm.com/book/en/v2",
            "sql": "https://www.postgresql.org/docs/current/tutorial.html",
            "web programming": "https://developer.mozilla.org/en-US/docs/Learn_web_development",
            "web services": "https://developer.mozilla.org/en-US/docs/Web/HTTP",
            "software testing": "https://docs.pytest.org/",
            "web application security": "https://owasp.org/www-project-top-ten/"
        }

    def get_skill_description(self, uri):

        if not uri:
            return ""

        with sqlite3.connect(DB_PATH) as conn:

            row = conn.execute("""
                SELECT description
                FROM esco_skills
                WHERE conceptUri = ?
            """, (uri,)).fetchone()

        return row[0] if row and row[0] else ""

    def find_resource(self, skill):

        skill_lower = skill.lower()

        for keyword in sorted(
            self.resources,
            key=len,
            reverse=True
        ):

            if keyword in skill_lower:

                return {
                    "url": self.resources[keyword],
                    "type": "Documentation"
                }

        return {
            "url": (
                "https://www.google.com/search?q=" +
                quote_plus(skill + " learning tutorial")
            ),
            "type": "Learning resource search"
        }

    def generate(self, report):

        recommendations = []

        candidates = (
            report["missing_skills"] +
            report["academic_only_skills"]
        )

        for item in candidates:

            skill = item["skill"]
            importance = item["importance"]

            academic = (
                item.get("evidence") ==
                "University course"
            )

            if importance == "essential":
                priority = "High"
            else:
                priority = "Medium"

            if academic:

                action = "Practice and verify"

                task = (
                    f"Complete a practical exercise "
                    f"demonstrating {skill} and "
                    f"document your results."
                )

                hours = 3

            else:

                action = "Learn and practice"

                task = (
                    f"Study the fundamentals of "
                    f"{skill}, complete a practical "
                    f"exercise and create evidence "
                    f"of your learning."
                )

                hours = 6

            resource = self.find_resource(skill)

            recommendations.append({
                "skill": skill,
                "skill_uri": item.get("skill_uri"),
                "description":
                    self.get_skill_description(
                        item.get("skill_uri")
                    ),
                "priority": priority,
                "action": action,
                "practical_task": task,
                "resource_url": resource["url"],
                "resource_type": resource["type"],
                "estimated_hours": hours,
                "status": "Not started"
            })

        recommendations.sort(
            key=lambda item: (
                item["priority"] != "High",
                item["estimated_hours"],
                item["skill"].lower()
            )
        )

        return recommendations

    def create_roadmap(
        self,
        recommendations,
        weekly_hours=10
    ):

        if weekly_hours < 1:
            raise ValueError(
                "Weekly hours must be positive."
            )

        roadmap = {}
        week = 1
        used_hours = 0

        for recommendation in recommendations:

            remaining = recommendation[
                "estimated_hours"
            ]

            while remaining > 0:

                available = weekly_hours - used_hours

                assigned = min(
                    available, remaining
                )

                roadmap.setdefault(
                    f"Week {week}", []
                ).append({
                    **recommendation,
                    "scheduled_hours": assigned
                })

                used_hours += assigned
                remaining -= assigned

                if used_hours >= weekly_hours:

                    week += 1
                    used_hours = 0

        return roadmap


if __name__ == "__main__":

    report_path = (
        ROOT / "results" /
        "sample_gap_report.json"
    )

    with report_path.open(
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    engine = RecommendationEngine()

    recommendations = engine.generate(report)

    roadmap = engine.create_roadmap(
        recommendations,
        weekly_hours=10
    )

    print("\nPERSONALIZED LEARNING ROADMAP")
    print("=" * 50)

    for item in recommendations[:10]:

        print("\nSkill:", item["skill"])
        print("Priority:", item["priority"])
        print("Action:", item["action"])
        print("Task:", item["practical_task"])
        print("Resource:", item["resource_url"])
        print("Estimated hours:",
              item["estimated_hours"])

    output = {
        "total_recommendations":
            len(recommendations),
        "estimated_total_hours":
            sum(item["estimated_hours"]
                for item in recommendations),
        "recommendations": recommendations,
        "roadmap": roadmap
    }

    output_path = (
        ROOT / "results" /
        "learning_roadmap.json"
    )

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nTotal recommendations:",
          len(recommendations))

    print("Total learning weeks:",
          len(roadmap))

    print("Roadmap saved:", output_path)

    print("\nRECOMMENDATION ENGINE COMPLETE")
