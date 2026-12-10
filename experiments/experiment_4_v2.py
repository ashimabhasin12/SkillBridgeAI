
import sqlite3
import sys
import time
import re

import pandas as pd

from pathlib import Path
from functools import lru_cache
from contextlib import closing


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ai_engine"))

from gap_analyzer import GapAnalyzer
from ai_engine.competency_engine_v2 import CompetencyEngineV2


DB_PATH = ROOT / "database" / "skillbridge.db"

RESULTS = ROOT / "results" / "version_2"

RESULTS.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

print("=" * 65)
print("EXPERIMENT 4 V2: STUDENT COMPETENCY COVERAGE")
print("=" * 65)


# 1. Load the original student dataset

with closing(sqlite3.connect(DB_PATH)) as conn:

    students = pd.read_sql_query("""
        SELECT student_id,
               current_course,
               technical_skills,
               programming_languages,
               soft_skills,
               job_role_aspiration
        FROM student_profiles
        ORDER BY student_id
    """, conn).fillna("")

    occupations = pd.read_sql_query("""
        SELECT conceptUri, preferredLabel
        FROM esco_occupations
    """, conn)


print("Student profiles:", len(students))


# 2. Preserve the original occupation mappings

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
                "label": selected["preferredLabel"],
                "candidate_count": len(matches)
            }

            break


print("\nOCCUPATION MAPPINGS")

for role, mapping in role_mapping.items():

    print(role, "->", mapping["label"])


# 3. Initialize both engines

original = GapAnalyzer()

improved = CompetencyEngineV2()


# Cache repeated student skill phrases.

@lru_cache(maxsize=10000)
def original_extract(phrase):

    results = original.extractor.extract(
        phrase
    )

    return frozenset(
        item["skill_uri"]
        for item in results
        if item.get("skill_uri")
        and not item.get("ambiguous")
    )


@lru_cache(maxsize=10000)
def improved_extract(phrase, occupation_uri):

    result = improved.match(
        text=phrase,
        occupation_uri=occupation_uri,
        use_semantic=True,
        threshold=0.65,
        margin=0.05,
        evidence_source="Student-reported"
    )

    direct = frozenset(
        item["skill_uri"]
        for item in result["direct_matches"]
    )

    candidates = frozenset(
        item["skill_uri"]
        for item in result["semantic_candidates"]
    )

    return direct, candidates, result


@lru_cache(maxsize=32)
def required_skills(uri):

    return original.get_required_skills(uri)


def split_fields(*fields):

    phrases = []

    for field in fields:

        phrases.extend(
            phrase.strip()
            for phrase in re.split(
                r"[,;\n]+", str(field)
            )
            if phrase.strip()
        )

    return list(dict.fromkeys(phrases))


# 4. Apply the original weighted metric

def calculate_coverage(skill_ids, required):

    total_weight = 0
    matched_weight = 0

    matched = []

    for item in required:

        weight = (
            2 if item["importance"] == "essential"
            else 1
        )

        total_weight += weight

        if item["skill_uri"] in skill_ids:

            matched_weight += weight
            matched.append(item["skill"])

    score = (
        matched_weight / total_weight * 100
        if total_weight else 0
    )

    return round(score, 2), len(matched)


# 5. Evaluate the three configurations

def evaluate_phrases(phrases, occupation_uri):

    original_ids = set()
    improved_ids = set()
    candidate_ids = set()

    for phrase in phrases:

        original_ids.update(
            original_extract(phrase)
        )

        direct, candidates, _ = improved_extract(
            phrase, occupation_uri
        )

        improved_ids.update(direct)
        candidate_ids.update(candidates)

    return (
        original_ids,
        improved_ids,
        improved_ids | candidate_ids
    )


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
    uri = occupation["uri"]

    required = required_skills(uri)

    if not required:

        skipped.append({
            "student_id": student.student_id,
            "role": role,
            "reason": "No occupational competencies"
        })

        continue

    technical = split_fields(
        student.technical_skills
    )

    combined = split_fields(
        student.technical_skills,
        student.programming_languages,
        student.soft_skills
    )

    tech_a, tech_b, tech_c = evaluate_phrases(
        technical, uri
    )

    all_a, all_b, all_c = evaluate_phrases(
        combined, uri
    )

    a_tech, _ = calculate_coverage(
        tech_a, required
    )

    b_tech, _ = calculate_coverage(
        tech_b, required
    )

    c_tech, _ = calculate_coverage(
        tech_c, required
    )

    a_all, a_count = calculate_coverage(
        all_a, required
    )

    b_all, b_count = calculate_coverage(
        all_b, required
    )

    c_all, c_count = calculate_coverage(
        all_c, required
    )

    results.append({

        "student_id": student.student_id,

        "target_role": role,

        "esco_occupation":
            occupation["label"],

        "occupation_uri": uri,

        "required_competencies":
            len(required),

        "v1_technical_coverage":
            a_tech,

        "v2_direct_technical_coverage":
            b_tech,

        "v2_candidate_technical_coverage":
            c_tech,

        "v1_combined_coverage":
            a_all,

        "v2_direct_combined_coverage":
            b_all,

        "v2_candidate_combined_coverage":
            c_all,

        "direct_difference_pp":
            round(b_all - a_all, 2),

        "candidate_difference_pp":
            round(c_all - a_all, 2),

        "v1_matched_count":
            a_count,

        "v2_direct_matched_count":
            b_count,

        "v2_candidate_inclusive_count":
            c_count
    })

    if (index + 1) % 25 == 0:

        print(
            f"Processed {index + 1}"
            f"/{len(students)}",
            flush=True
        )


# 6. Export results

df = pd.DataFrame(results)

if df.empty:

    raise RuntimeError(
        "No student profiles evaluated."
    )


df.to_csv(
    RESULTS / "experiment_4_v2_students.csv",
    index=False
)


pd.DataFrame(
    skipped,
    columns=["student_id", "role", "reason"]
).to_csv(
    RESULTS / "experiment_4_v2_skipped.csv",
    index=False
)


# 7. Calculate occupation-level results

role_summary = df.groupby(
    "target_role"
).agg(

    students=("student_id", "count"),

    original_coverage=(
        "v1_combined_coverage", "mean"
    ),

    improved_direct_coverage=(
        "v2_direct_combined_coverage", "mean"
    ),

    candidate_inclusive_coverage=(
        "v2_candidate_combined_coverage", "mean"
    ),

    direct_difference_pp=(
        "direct_difference_pp", "mean"
    ),

    candidate_difference_pp=(
        "candidate_difference_pp", "mean"
    )

).reset_index().round(4)


role_summary.to_csv(
    RESULTS / "experiment_4_v2_roles.csv",
    index=False
)


# 8. Overall comparative results

summary = {

    "total_profiles": len(students),

    "evaluated_profiles": len(df),

    "skipped_profiles": len(skipped),

    "v1_mean_technical_coverage":
        df["v1_technical_coverage"].mean(),

    "v2_mean_direct_technical_coverage":
        df["v2_direct_technical_coverage"].mean(),

    "v1_mean_combined_coverage":
        df["v1_combined_coverage"].mean(),

    "v2_mean_direct_coverage":
        df["v2_direct_combined_coverage"].mean(),

    "v2_mean_candidate_inclusive_coverage":
        df["v2_candidate_combined_coverage"].mean(),

    "mean_direct_difference_pp":
        df["direct_difference_pp"].mean(),

    "mean_candidate_difference_pp":
        df["candidate_difference_pp"].mean(),

    "profiles_with_direct_increase": int(
        (df["direct_difference_pp"] > 0).sum()
    ),

    "profiles_with_direct_decrease": int(
        (df["direct_difference_pp"] < 0).sum()
    ),

    "profiles_with_no_direct_change": int(
        (df["direct_difference_pp"] == 0).sum()
    ),

    "semantic_threshold": 0.65,

    "semantic_margin": 0.05,

    "execution_time_seconds":
        time.perf_counter() - started
}


pd.DataFrame([summary]).to_csv(
    RESULTS / "experiment_4_v2_summary.csv",
    index=False
)


# 9. Basic validation

assert len(df) + len(skipped) == len(students)

assert (
    df["v2_candidate_combined_coverage"]
    >= df["v2_direct_combined_coverage"]
).all()

for column in [

    "v1_combined_coverage",

    "v2_direct_combined_coverage",

    "v2_candidate_combined_coverage"

]:

    assert df[column].between(0, 100).all()


print("\nRESULTS BY PROFESSION")

print(
    role_summary.to_string(index=False)
)

print("\nOVERALL COMPARISON")

for key, value in summary.items():

    print(key, ":", value)

print("\nOriginal cache:")
print(original_extract.cache_info())

print("\nImproved cache:")
print(improved_extract.cache_info())

print("\nConsistency checks: PASSED")

print("\nResults saved to:", RESULTS)

print("\nEXPERIMENT 4 V2 COMPLETE")
