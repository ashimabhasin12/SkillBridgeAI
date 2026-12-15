
import time

from .canada_demand_engine import CanadaDemandEngine


class RecommendationEngineV2:

    VERSION = "2.1"

    LEARNING_RESOURCES = {
        "python": "https://docs.python.org/3/tutorial/",
        "javascript": "https://developer.mozilla.org/en-US/docs/Web/JavaScript",
        "html": "https://developer.mozilla.org/en-US/docs/Web/HTML",
        "css": "https://developer.mozilla.org/en-US/docs/Web/CSS",
        "sql": "https://www.postgresql.org/docs/current/tutorial-sql.html",
        "git": "https://git-scm.com/book/en/v2",
        "react": "https://react.dev/learn",
        "java": "https://dev.java/learn/",
        "docker": "https://docs.docker.com/get-started/",
        "aws": "https://skillbuilder.aws/",
        "azure": "https://learn.microsoft.com/en-us/training/azure/",
        "machine learning": "https://scikit-learn.org/stable/tutorial/"
    }

    PRACTICAL_ACTIVITIES = {
        "python":
            "Build a Python program that processes "
            "a dataset and includes automated tests.",

        "javascript":
            "Build an interactive application using "
            "JavaScript and asynchronous requests.",

        "sql":
            "Design a relational database and write "
            "queries involving joins and aggregation.",

        "git":
            "Create a Git repository, manage branches "
            "and resolve a merge conflict.",

        "html":
            "Create a semantic and accessible webpage.",

        "css":
            "Build a responsive webpage using "
            "Flexbox and Grid.",

        "react":
            "Build a component-based application "
            "with state management.",

        "java":
            "Build an object-oriented application "
            "with unit tests.",

        "docker":
            "Containerize an application and verify "
            "that it runs consistently.",

        "machine learning":
            "Train and evaluate a classification model "
            "using separate training and test data."
    }

    def __init__(self):

        self.canada = CanadaDemandEngine()

    def find_demand_evidence(self, skill, records):

        normalized = self.canada.normalize(skill)

        matches = []

        for row in records:

            if (
                self.canada.normalize(
                    row["competency"]
                ) == normalized
            ):

                matches.append({
                    "competency": row["competency"],
                    "category": row["category"],
                    "job_postings": row["job_postings"],
                    "source_file": row["source_file"],
                    "filter_status": row["filter_status"],
                    "source": row["source"]
                })

        return matches

    def get_activity(self, skill):

        normalized = self.canada.normalize(skill)

        return self.PRACTICAL_ACTIVITIES.get(
            normalized,
            (
                f"Complete a small practical task "
                f"demonstrating {skill}. Document "
                f"the implementation and evaluate "
                f"the result against explicit criteria."
            )
        )

    def generate(self, report):

        started = time.perf_counter()

        demand_records = self.canada.get_records()

        recommendations = []

        groups = [
            (
                report.get("pending_verification", []),
                "Verify candidate match"
            ),
            (
                report.get("academic_only_skills", []),
                "Apply academic knowledge"
            ),
            (
                report.get("missing_skills", []),
                "Assess or develop competency"
            )
        ]

        seen = set()

        for skills, recommendation_type in groups:

            for item in skills:

                uri = item.get("skill_uri")
                skill = item["skill"]

                identifier = (
                    uri or self.canada.normalize(skill)
                )

                if identifier in seen:
                    continue

                seen.add(identifier)

                importance = item.get(
                    "importance", "optional"
                )

                priority = (
                    "High"
                    if importance == "essential"
                    else "Medium"
                )

                demand = self.find_demand_evidence(
                    skill, demand_records
                )

                normalized = self.canada.normalize(
                    skill
                )

                if recommendation_type == "Verify candidate match":

                    action = (
                        "Review the original evidence "
                        "and complete a targeted assessment "
                        "before accepting the match."
                    )

                elif recommendation_type == "Apply academic knowledge":

                    action = (
                        "Demonstrate the academic competency "
                        "through practical implementation."
                    )

                else:

                    action = (
                        "Assess existing ability first. "
                        "If necessary, complete targeted "
                        "learning and practical training."
                    )

                recommendations.append({
                    "skill_uri": uri,
                    "skill": skill,
                    "importance": importance,
                    "priority": priority,
                    "recommendation_type":
                        recommendation_type,
                    "recommended_action": action,
                    "practical_activity":
                        self.get_activity(skill),
                    "learning_resource":
                        self.LEARNING_RESOURCES.get(
                            normalized
                        ),
                    "canadian_demand_evidence": demand,
                    "academic_sources":
                        item.get("academic_sources", []),
                    "estimated_hours":
                        2 if recommendation_type ==
                        "Verify candidate match"
                        else 4,
                    "estimated_hours_validated": False,
                    "demand_weighted_priority": False
                })

        type_order = {
            "Verify candidate match": 0,
            "Apply academic knowledge": 1,
            "Assess or develop competency": 2
        }

        recommendations.sort(
            key=lambda item: (
                item["priority"] != "High",
                type_order[
                    item["recommendation_type"]
                ],
                item["skill"].casefold()
            )
        )

        return {
            "engine_version": self.VERSION,
            "occupation": report.get("occupation"),
            "occupation_uri":
                report.get("occupation_uri"),
            "total_recommendations":
                len(recommendations),
            "high_priority_count": sum(
                item["priority"] == "High"
                for item in recommendations
            ),
            "recommendations": recommendations,
            "demand_weighting_enabled": False,
            "execution_time": round(
                time.perf_counter() - started, 4
            ),
            "limitations": [
                "Canadian dataset filters remain unconfirmed.",
                "Posting counts are not combined.",
                "Learning durations are planning estimates.",
                "Recommendations do not establish proficiency.",
                "Missing evidence does not prove missing ability."
            ]
        }

    def create_roadmap(
        self,
        recommendations,
        hours_per_week=10
    ):

        if hours_per_week <= 0:

            raise ValueError(
                "Weekly study hours must be positive."
            )

        weeks = []
        week_number = 1
        activities = []
        remaining = hours_per_week

        for item in recommendations:

            hours = item["estimated_hours"]

            while hours > 0:

                allocated = min(
                    remaining, hours
                )

                activities.append({
                    "skill": item["skill"],
                    "priority": item["priority"],
                    "activity":
                        item["practical_activity"],
                    "allocated_hours": allocated
                })

                hours -= allocated
                remaining -= allocated

                if remaining == 0:

                    weeks.append({
                        "week": week_number,
                        "activities": activities,
                        "total_hours": hours_per_week
                    })

                    week_number += 1
                    activities = []
                    remaining = hours_per_week

        if activities:

            weeks.append({
                "week": week_number,
                "activities": activities,
                "total_hours":
                    hours_per_week - remaining
            })

        return {
            "total_weeks": len(weeks),
            "hours_per_week": hours_per_week,
            "total_estimated_hours": sum(
                week["total_hours"]
                for week in weeks
            ),
            "weeks": weeks,
            "duration_validated": False
        }


if __name__ == "__main__":

    engine = RecommendationEngineV2()

    sample_report = {
        "occupation": "Software developer",

        "pending_verification": [
            {
                "skill_uri": "test:python",
                "skill": "Python",
                "importance": "essential"
            }
        ],

        "academic_only_skills": [
            {
                "skill_uri": "test:sql",
                "skill": "SQL",
                "importance": "essential"
            }
        ],

        "missing_skills": [
            {
                "skill_uri": "test:docker",
                "skill": "Docker",
                "importance": "optional"
            },
            {
                "skill_uri": "test:javascript",
                "skill": "JavaScript",
                "importance": "essential"
            }
        ]
    }

    result = engine.generate(sample_report)

    print("=" * 60)
    print("SKILLBRIDGEAI RECOMMENDATION ENGINE V2")
    print("=" * 60)

    for item in result["recommendations"]:

        print("\nCompetency:", item["skill"])
        print("Priority:", item["priority"])
        print("Type:", item["recommendation_type"])
        print("Activity:", item["practical_activity"])

        print(
            "Canadian evidence records:",
            len(item["canadian_demand_evidence"])
        )

    roadmap = engine.create_roadmap(
        result["recommendations"],
        hours_per_week=10
    )

    print("\nTotal recommendations:",
          result["total_recommendations"])

    print("Estimated learning hours:",
          roadmap["total_estimated_hours"])

    print("Roadmap weeks:",
          roadmap["total_weeks"])

    assert result["total_recommendations"] == 4

    assert sum(
        week["total_hours"]
        for week in roadmap["weeks"]
    ) == 14

    print("\nRECOMMENDATION ENGINE V2 TEST COMPLETE")
