
import sqlite3
import sys
import time
import re
import pandas as pd

from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from gap_analyzer import GapAnalyzer

DB_PATH = ROOT / "database" / "skillbridge.db"

RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

started = time.perf_counter()

print("=" * 60)
print("EXPERIMENT 4: STUDENT COMPETENCY COVERAGE")
print("=" * 60)


# 1. Load anonymized student profiles

with sqlite3.connect(DB_PATH) as conn:

    students = pd.read_sql_query("""
        SELECT student_id,
               current_course,
               technical_skills,
               programming_languages,
               soft_skills,
               job_role_aspiration
        FROM student_profiles
    """, conn).fillna("")

    occupations = pd.read_sql_query("""
        SELECT conceptUri,
               preferredLabel
        FROM esco_occupations
    """, conn)

print("Student profiles:", len(students))


# 2. Map career aspirations to ESCO occupations

ROLE_QUERIES = {
    "Software Developer": [
        "software developer"
    ],
    "Data Scientist": [
        "data scientist"
    ],
    "AI Engineer": [
        "artificial intelligence engineer",
        "artificial intelligence specialist"
    ],
 "Cybersecurity Expert": [
    "ICT security administrator"
],
    "Cloud Architect": [
        "cloud architect",
        "cloud computing architect"
    ],
    "Business Analyst": [
        "business analyst",
        "ICT business analyst"
    ]
}

role_mapping = {}

for role, candidates in ROLE_QUERIES.items():

    for candidate in candidates:

        matches = occupations[
            occupations["preferredLabel"]
            .str.casefold()
            .eq(candidate.casefold())
        ]

        if not matches.empty:

            selected = matches.iloc[0]

            role_mapping[role] = {
                "uri": selected["conceptUri"],
                "label": selected["preferredLabel"]
            }

            break

    if role not in role_mapping:

        print("Unresolved role:", role)


print("\nOCCUPATION MAPPING")

for role, mapping in role_mapping.items():

    print(role, "->", mapping["label"])


# 3. Initialize knowledge engine

analyzer = GapAnalyzer()


@lru_cache(maxsize=2048)
def extract_cached(text):

    results = analyzer.extractor.extract(text)

    return frozenset(
        item["skill_uri"]
        for item in results
        if item.get("skill_uri")
        and not item.get("ambiguous")
    )


def extract_fields(*fields):

    skills = set()

    for field in fields:

        phrases = re.split(
            r"[,;\n]+", str(field)
        )

        for phrase in phrases:

            phrase = phrase.strip()

            if phrase:

                skills.update(
                    extract_cached(phrase)
                )

    return skills


@lru_cache(maxsize=32)
def required_skills(uri):

    return analyzer.get_required_skills(uri)


# 4. Calculate weighted knowledge coverage

def calculate_coverage(skill_ids, required):

    total_weight = 0
    matched_weight = 0

    matched = []
    missing = []

    for item in required:

        weight = (
            2 if item["importance"] == "essential"
            else 1
        )

        total_weight += weight

        if item["skill_uri"] in skill_ids:

            matched_weight += weight
            matched.append(item["skill"])

        else:

            missing.append(item["skill"])

    score = (
        matched_weight / total_weight * 100
        if total_weight else 0
    )

    return {
        "coverage": round(score, 2),
        "matched": matched,
        "missing": missing
    }


# 5. Evaluate student profiles

results = []
skipped = []

for index, student in enumerate(
    students.itertuples(index=False)
):

    role = student.job_role_aspiration

    if role not in role_mapping:

        skipped.append({
            "student_id": student.student_id,
            "role": role,
            "reason": "Unresolved occupation"
        })

        continue

    occupation = role_mapping[role]

    required = required_skills(
        occupation["uri"]
    )

    if not required:

        skipped.append({
            "student_id": student.student_id,
            "role": role,
            "reason": "No occupation skills"
        })

        continue

    # Configuration A
    # Technical skills only

    technical = extract_fields(
        student.technical_skills
    )

    result_a = calculate_coverage(
        technical,
        required
    )

    # Configuration B
    # All available self-reported skill fields

    all_skills = technical | extract_fields(
        student.programming_languages,
        student.soft_skills
    )

    result_b = calculate_coverage(
        all_skills,
        required
    )

    improvement = (
        result_b["coverage"]
        - result_a["coverage"]
    )

    results.append({
        "student_id": student.student_id,
        "academic_program": student.current_course,
        "target_role": role,
        "esco_occupation": occupation["label"],
        "required_competencies": len(required),

        "technical_only_coverage":
            result_a["coverage"],

        "combined_profile_coverage":
            result_b["coverage"],

        "coverage_difference_pp":
            round(improvement, 2),

        "technical_only_matches":
            len(result_a["matched"]),

        "combined_profile_matches":
            len(result_b["matched"]),

        "remaining_unmatched":
            len(result_b["missing"]),

        "missing_skill_evidence":
            " | ".join(result_b["missing"])
    })

    if (index + 1) % 50 == 0:

        print(
            f"Processed {index + 1}"
            f"/{len(students)}"
        )


# 6. Export individual results

df = pd.DataFrame(results)

if df.empty:

    raise RuntimeError(
        "No student profiles could be evaluated."
    )

df.to_csv(
    RESULTS / "experiment_4_student_results.csv",
    index=False
)

pd.DataFrame(
    skipped,
    columns=["student_id", "role", "reason"]
).to_csv(
    RESULTS / "experiment_4_skipped.csv",
    index=False
)


# 7. Summarize results by target profession

role_summary = df.groupby(
    "target_role"
).agg(
    students=("student_id", "count"),

    mean_technical_coverage=(
        "technical_only_coverage", "mean"
    ),

    mean_combined_coverage=(
        "combined_profile_coverage", "mean"
    ),

    mean_coverage_difference_pp=(
        "coverage_difference_pp", "mean"
    )
).reset_index().round(4)

role_summary.to_csv(
    RESULTS / "experiment_4_role_summary.csv",
    index=False
)


# 8. Calculate overall statistics

summary = {
    "total_profiles": len(students),

    "evaluated_profiles": len(df),

    "skipped_profiles": len(skipped),

    "mean_technical_coverage":
        df["technical_only_coverage"].mean(),

    "mean_combined_coverage":
        df["combined_profile_coverage"].mean(),

    "mean_coverage_difference_pp":
        df["coverage_difference_pp"].mean(),

    "profiles_with_increased_coverage":
        int(
            (df["coverage_difference_pp"] > 0).sum()
        ),

    "profiles_without_change":
        int(
            (df["coverage_difference_pp"] == 0).sum()
        ),

    "execution_time_seconds":
        time.perf_counter() - started
}

pd.DataFrame([summary]).to_csv(
    RESULTS / "experiment_4_summary.csv",
    index=False
)


print("\nRESULTS BY PROFESSION")

print(
    role_summary.to_string(index=False)
)

print("\nOVERALL RESULTS")

for key, value in summary.items():

    print(key, ":", value)

print("\nCache statistics:")

print(extract_cached.cache_info())

print("\nEXPERIMENT 4 COMPLETE")
