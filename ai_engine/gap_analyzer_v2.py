
import sqlite3
import time

from contextlib import closing
from pathlib import Path

from .competency_engine_v2 import CompetencyEngineV2


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


class GapAnalyzerV2:

    VERSION = "2.1"

    def __init__(self):

        self.db_path = DB_PATH
        self.engine = CompetencyEngineV2()

    def get_courses(self, course_codes):

        normalized = list(dict.fromkeys(
            code.replace(" ", "").upper()
            for code in course_codes
        ))

        if not normalized:
            return []

        placeholders = ",".join(
            "?" for _ in normalized
        )

        with closing(
            sqlite3.connect(self.db_path)
        ) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute(f"""
                SELECT course_code,
                       course_name,
                       competencies
                FROM university_courses
                WHERE UPPER(
                    REPLACE(course_code, ' ', '')
                ) IN ({placeholders})
                ORDER BY course_code
            """, normalized).fetchall()

        return [dict(row) for row in rows]

    def get_occupation(self, occupation_uri):

        with closing(
            sqlite3.connect(self.db_path)
        ) as conn:

            conn.row_factory = sqlite3.Row

            row = conn.execute("""
                SELECT conceptUri,
                       preferredLabel
                FROM esco_occupations
                WHERE conceptUri = ?
            """, (occupation_uri,)).fetchone()

        return dict(row) if row else None

    @staticmethod
    def weight(skill):

        return (
            2 if skill["importance"] == "essential"
            else 1
        )

    def analyze(
        self,
        resume_text,
        occupation_uri,
        course_codes=None,
        use_semantic=True,
        threshold=0.65,
        margin=0.05
    ):

        started = time.perf_counter()

        course_codes = course_codes or []

        occupation = self.get_occupation(
            occupation_uri
        )

        if occupation is None:

            raise ValueError(
                "Invalid occupation identifier."
            )

        required = self.engine.get_required_skills(
            occupation_uri
        )

        if not required:

            raise ValueError(
                "No occupational requirements found."
            )

        # Stage 1: Student-reported evidence

        resume_result = self.engine.match(
            text=resume_text,
            occupation_uri=occupation_uri,
            use_semantic=use_semantic,
            threshold=threshold,
            margin=margin,
            evidence_source="Student-reported"
        )

        resume_matches = {
            item["skill_uri"]: item
            for item in resume_result["direct_matches"]
        }

        # Stage 2: Academic evidence

        courses = self.get_courses(course_codes)

        academic_matches = {}
        academic_candidates = []
        academic_ambiguous = []
        academic_unmatched = []

        for course in courses:

            result = self.engine.match(
                text=course["competencies"] or "",
                occupation_uri=occupation_uri,
                use_semantic=use_semantic,
                threshold=threshold,
                margin=margin,
                evidence_source=course["course_code"]
            )

            for item in result["direct_matches"]:

                uri = item["skill_uri"]

                academic_matches.setdefault(
                    uri, []
                ).append({
                    "course_code": course["course_code"],
                    "course_name": course["course_name"],
                    "evidence": item["evidence"]
                })

            academic_candidates.extend(
                result["semantic_candidates"]
            )

            academic_ambiguous.extend(
                {
                    **item,
                    "course_code": course["course_code"]
                }
                for item in result["ambiguous_matches"]
            )

            academic_unmatched.extend(
                {
                    **item,
                    "course_code": course["course_code"]
                }
                for item in result["unmatched_evidence"]
            )

        # Stage 3: Separate candidate matches
        # from directly matched evidence.

        semantic_candidates = (
            resume_result["semantic_candidates"]
            + academic_candidates
        )

        candidate_uris = {
            item["skill_uri"]
            for item in semantic_candidates
        }

        # Preserve unresolved exact-alias collisions as review candidates.
        ambiguous_by_uri = {}
        for source, items in (
            ("Student-reported", resume_result["ambiguous_matches"]),
            ("Academic", academic_ambiguous),
        ):
            for item in items:
                for uri in item["candidate_uris"]:
                    ambiguous_by_uri.setdefault(uri, []).append({
                        **item, "skill_uri": uri,
                        "evidence_source": item.get("course_code", source),
                        "method": "Ambiguous normalized alias"
                    })

        matched = []
        academic_only = []
        pending_verification = []
        missing = []

        total_weight = 0
        resume_weight = 0
        academic_weight = 0
        candidate_weight = 0

        # Stage 4: Classify occupational requirements

        for skill in required:

            uri = skill["skill_uri"]
            weight = self.weight(skill)

            total_weight += weight

            record = {
                "skill_uri": uri,
                "skill": skill["skill"],
                "importance": skill["importance"],
                "weight": weight
            }

            if uri in resume_matches:

                matched.append({
                    **record,
                    "status": "Student-reported evidence",
                    "evidence":
                        resume_matches[uri]["evidence"],
                    "method":
                        resume_matches[uri]["method"],
                    "academic_sources":
                        academic_matches.get(uri, [])
                })

                resume_weight += weight

            elif uri in academic_matches:

                academic_only.append({
                    **record,
                    "status": "Academic evidence only",
                    "academic_sources":
                        academic_matches[uri]
                })

                academic_weight += weight

            elif uri in candidate_uris or uri in ambiguous_by_uri:

                pending_verification.append({
                    **record,
                    "status": ("Ambiguous alias candidate" if uri in ambiguous_by_uri
                               else "Semantic candidate"),
                    "evidence": [
                        item
                        for item in semantic_candidates
                        if item["skill_uri"] == uri
                    ] + ambiguous_by_uri.get(uri, [])
                })

                candidate_weight += weight

            else:

                missing.append({
                    **record,
                    "status": "No matching evidence"
                })

        # Stage 5: Calculate coverage metrics

        def percentage(value):

            return round(
                value / total_weight * 100, 2
            ) if total_weight else None

        resume_coverage = percentage(
            resume_weight
        )

        academic_coverage = percentage(
            academic_weight
        )

        combined_coverage = percentage(
            resume_weight + academic_weight
        )

        candidate_inclusive_coverage = percentage(
            resume_weight
            + academic_weight
            + candidate_weight
        )

        found_codes = {
            item["course_code"]
            .replace(" ", "").upper()
            for item in courses
        }

        unresolved_courses = [
            code for code in course_codes
            if code.replace(" ", "").upper()
            not in found_codes
        ]

        return {
            "engine_version": self.VERSION,
            "analysis_method": "competency_v2",
            "occupation_uri": occupation_uri,
            "occupation": occupation["preferredLabel"],

            "total_required_skills": len(required),

            "resume_match_score": resume_coverage,

            "academic_only_coverage":
                academic_coverage,

            "combined_coverage_score":
                combined_coverage,

            "candidate_inclusive_coverage":
                candidate_inclusive_coverage,

            "matched_count": len(matched),

            "academic_only_count":
                len(academic_only),

            "pending_verification_count":
                len(pending_verification),

            "missing_count": len(missing),

            "matched_skills": matched,

            "academic_only_skills":
                academic_only,

            "pending_verification":
                pending_verification,

            "missing_skills": missing,

            "ambiguous_evidence": {
                "student":
                    resume_result["ambiguous_matches"],
                "academic":
                    academic_ambiguous
            },

            "unmatched_evidence": {
                "student":
                    resume_result["unmatched_evidence"],
                "academic":
                    academic_unmatched
            },

            "resume_skills":
                resume_result["direct_matches"],

            "academic_skills": [
                {
                    "skill_uri": uri,
                    "sources": sources
                }
                for uri, sources
                in academic_matches.items()
            ],

            "courses": courses,

            "unresolved_courses":
                unresolved_courses,

            "semantic_enabled": use_semantic,

            "semantic_threshold": threshold,

            "semantic_margin": margin,

            "execution_time": round(
                time.perf_counter() - started, 4
            ),

            "limitations": [
                "Reported skills do not prove proficiency.",
                "Academic coverage does not prove mastery.",
                "Semantic and ambiguous alias candidates require verification.",
                "Candidate-inclusive coverage counts possible concept links, not confirmed distinct competencies; ambiguous aliases may contribute multiple candidates.",
                "Missing evidence does not prove missing ability.",
                "University mappings remain provisional."
            ]
        }


if __name__ == "__main__":

    analyzer = GapAnalyzerV2()

    with closing(
        sqlite3.connect(DB_PATH)
    ) as conn:

        rows = conn.execute("""
            SELECT conceptUri, preferredLabel
            FROM esco_occupations
            WHERE LOWER(preferredLabel) = ?
        """, ("web developer",)).fetchall()

    if len(rows) != 1:

        raise RuntimeError(
            "Unique web developer occupation not found."
        )

    occupation_uri, occupation_name = rows[0]

    report = analyzer.analyze(
        resume_text=(
            "Python, JavaScript, HTML, CSS, "
            "SQL, Git, React, Database Design"
        ),
        occupation_uri=occupation_uri,
        course_codes=[
            "COMP2680",
            "COMP3520",
            "COMP3610",
            "COMP4621"
        ],
        use_semantic=False
    )

    print("=" * 60)
    print("SKILLBRIDGEAI GAP ANALYZER V2")
    print("=" * 60)

    fields = [
        "occupation",
        "total_required_skills",
        "matched_count",
        "academic_only_count",
        "pending_verification_count",
        "missing_count",
        "resume_match_score",
        "combined_coverage_score",
        "candidate_inclusive_coverage",
        "unresolved_courses",
        "execution_time"
    ]

    for field in fields:

        print(field, ":", report[field])

    classified = (
        report["matched_count"]
        + report["academic_only_count"]
        + report["pending_verification_count"]
        + report["missing_count"]
    )

    assert (
        classified == report["total_required_skills"]
    )

    print("\nClassification consistency: PASSED")
    print("GAP ANALYZER V2 TEST COMPLETE")
