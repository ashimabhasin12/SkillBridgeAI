
import sqlite3
import re
import unicodedata
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


class CanadaDemandEngine:

    ALIASES = {
        "cascading style sheets css": "css",
        "cascading style sheets": "css",
        "hypertext markup language html": "html",
        "hypertext markup language": "html",
        "c# programming language": "c#",
        "c++ programming language": "c++",
        "angular web framework": "angular",
        "react javascript library": "react",
        "artificial intelligence ai": "artificial intelligence",
        "agile methodology": "agile",
        "continuous integration ci": "ci",
        "continuous delivery cd": "cd",
        "python programming language": "python",
        "python computer programming": "python",
        "java programming language": "java",
        "java computer programming": "java",
        "javascript programming language": "javascript",
        "sql programming language": "sql",
        "git version control system": "git",
        "amazon web services": "aws",
        "microsoft azure": "azure",
        "react js javascript library": "react",
        "react js": "react",
        "reactjs": "react",
        "application programming interface api": "api",
        "application programming interface": "api",
        "restful api": "rest api",
        "structured query language": "sql",
        "continuous integration continuous delivery": "ci cd",
        "continuous integration continuous deployment": "ci cd"
    }

    def __init__(self, db_path=DB_PATH):

        self.db_path = db_path

        if not self.db_path.exists():
            raise FileNotFoundError(self.db_path)

    @classmethod
    def normalize(cls, value):

        value = unicodedata.normalize(
            "NFKC", str(value)
        ).casefold().strip()

        value = re.sub(
            r"[^\w+#]+", " ", value
        ).strip()

        value = re.sub(r"\s+", " ", value)

        return cls.ALIASES.get(value, value)

    def get_records(self, category=None):

        query = """
            SELECT *
            FROM canadian_competency_demand
        """

        params = []

        if category:

            query += " WHERE category = ?"
            params.append(category)

        query += " ORDER BY job_postings DESC"

        with closing(
            sqlite3.connect(self.db_path)
        ) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute(
                query, params
            ).fetchall()

        return [dict(row) for row in rows]

    def get_unique_competencies(
        self,
        include_certifications=False
    ):

        records = self.get_records()

        grouped = {}

        for row in records:

            if (
                not include_certifications
                and row["category"] == "Certification"
            ):
                continue

            key = self.normalize(
                row["competency"]
            )

            if key not in grouped:

                grouped[key] = {
                    "competency": row["competency"],
                    "normalized_competency": key,
                    "categories": [],
                    "observations": [],
                    "filter_verified": True
                }

            item = grouped[key]

            if row["category"] not in item["categories"]:

                item["categories"].append(
                    row["category"]
                )

            item["observations"].append(row)

            if str(
                row.get("filter_status", "")
            ).casefold() != "confirmed":

                item["filter_verified"] = False

        for item in grouped.values():

            counts = {
                row["job_postings"]
                for row in item["observations"]
            }

            item["count_conflict"] = len(counts) > 1

            item["job_postings"] = (
                next(iter(counts))
                if (
                    len(counts) == 1
                    and item["filter_verified"]
                )
                else None
            )

        return list(grouped.values())

    def get_top_skills(
        self, limit=10, category=None
    ):

        records = self.get_records(category)

        if category is None:

            records = [
                row for row in records
                if row["category"] != "Certification"
            ]

        return records[:limit]

    def analyze_student(self, student_skills):

        if isinstance(student_skills, str):

            student_skills = re.split(
                r"[,;\n]+", student_skills
            )

        student_set = {
            self.normalize(skill)
            for skill in student_skills
            if str(skill).strip()
        }

        competencies = (
            self.get_unique_competencies()
        )

        matched = []
        potential_gaps = []

        for item in competencies:

            record = dict(item)

            if (
                item["normalized_competency"]
                in student_set
            ):

                record["status"] = "Matching evidence"
                matched.append(record)

            else:

                record["status"] = "No matching evidence"
                potential_gaps.append(record)

        total = len(competencies)

        coverage = (
            len(matched) / total * 100
            if total else 0
        )

        verified = all(
            item["filter_verified"]
            and not item["count_conflict"]
            for item in competencies
        ) and total > 0

        weighted_coverage = None

        if verified:

            total_weight = sum(
                item["job_postings"]
                for item in competencies
            )

            matched_weight = sum(
                item["job_postings"]
                for item in matched
            )

            if total_weight:

                weighted_coverage = round(
                    matched_weight
                    / total_weight * 100,
                    2
                )

            potential_gaps.sort(
                key=lambda x: x["job_postings"],
                reverse=True
            )

        else:

            potential_gaps.sort(
                key=lambda x: x[
                    "normalized_competency"
                ]
            )

        return {
            "source": "LMIC Canadian Job Trends Dashboard",
            "matching_method": "Normalized exact matching",
            "total_competencies": total,
            "matched_count": len(matched),
            "potential_gap_count": len(potential_gaps),
            "competency_coverage": round(coverage, 2),
            "demand_weighted_coverage": weighted_coverage,
            "demand_ranking_available": verified,
            "matched_skills": matched,
            "potential_gaps": potential_gaps,
            "limitations": [
                "Matching evidence does not prove proficiency.",
                "Missing evidence does not prove missing ability.",
                "Coverage applies only to exported competencies.",
                "Posting counts overlap across skills.",
                "Demand weighting requires confirmed filters."
            ]
        }


if __name__ == "__main__":

    engine = CanadaDemandEngine()

    print("=" * 60)
    print("CANADIAN COMPETENCY DEMAND ENGINE")
    print("=" * 60)

    print("\nTotal database records:")

    print(len(engine.get_records()))

    print("\nTOP SOFTWARE SKILLS")

    for row in engine.get_top_skills(
        limit=10,
        category="Software Skill"
    ):

        print(
            row["competency"],
            "-",
            row["job_postings"],
            "postings"
        )

    sample_student = [
        "Python",
        "Java",
        "JavaScript",
        "SQL",
        "Git",
        "HTML",
        "CSS",
        "React"
    ]

    report = engine.analyze_student(
        sample_student
    )

    print("\nSAMPLE STUDENT ANALYSIS")

    print(
        "Total competencies:",
        report["total_competencies"]
    )

    print(
        "Matched competencies:",
        report["matched_count"]
    )

    print(
        "Potential gaps:",
        report["potential_gap_count"]
    )

    print(
        "Coverage:",
        report["competency_coverage"],
        "%"
    )

    print(
        "Demand-weighted coverage:",
        report["demand_weighted_coverage"]
    )

    print("\nMATCHED SKILLS")

    for item in report["matched_skills"]:
        print("-", item["competency"])

    print("\nPOTENTIAL GAPS (FIRST 10)")

    for item in report["potential_gaps"][:10]:
        print("-", item["competency"])

    print("\nCANADIAN DEMAND ENGINE TEST COMPLETE")
