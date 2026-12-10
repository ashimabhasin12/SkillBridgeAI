
import sqlite3
import sys
import re
import time
import unicodedata

import pandas as pd

from pathlib import Path
from collections import defaultdict
from contextlib import closing


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from gap_analyzer import GapAnalyzer


DB = ROOT / "database" / "skillbridge.db"

OUTPUT = ROOT / "results" / "version_2"

OUTPUT.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()


def normalize(value):

    value = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()

    return re.sub(
        r"\s+", " ", value
    ).strip()


def split_fields(*fields):

    phrases = set()

    for field in fields:

        for phrase in re.split(
            r"[,;\n]+", str(field)
        ):

            phrase = normalize(phrase)

            if phrase:
                phrases.add(phrase)

    return phrases


print("=" * 65)
print("EXPERIMENT 4 - COMPETENCY CROSSWALK EVALUATION")
print("=" * 65)


# 1. Load previous experimental results

baseline = pd.read_csv(
    OUTPUT / "experiment_4_v2_students.csv"
)

crosswalk = pd.read_csv(
    OUTPUT / "competency_crosswalk_v2_preliminary.csv"
).fillna("")

assert baseline["student_id"].is_unique

assert set(crosswalk["review_decision"]).issubset({
    "Equivalent",
    "Related",
    "Not supported"
})


# 2. Load student profiles

with closing(sqlite3.connect(DB)) as conn:

    students = pd.read_sql_query("""
        SELECT student_id,
               technical_skills,
               programming_languages,
               soft_skills,
               job_role_aspiration
        FROM student_profiles
        ORDER BY student_id
    """, conn).fillna("")


assert students["student_id"].is_unique

students = students.merge(
    baseline,
    on="student_id",
    how="inner",
    validate="one_to_one"
)

assert len(students) == len(baseline)

assert (
    students["job_role_aspiration"]
    == students["target_role"]
).all()


# 3. Create reviewed mapping indexes

equivalent_index = defaultdict(set)

related_index = defaultdict(set)

for row in crosswalk.itertuples(index=False):

    key = (
        row.target_role,
        row.occupation_uri,
        normalize(row.student_phrase)
    )

    if row.review_decision == "Equivalent":

        equivalent_index[key].add(
            row.esco_uri
        )

    elif row.review_decision == "Related":

        related_index[key].add(
            row.esco_uri
        )


# 4. Retrieve original occupational requirements

analyzer = GapAnalyzer()

requirements = {}

for uri in students["occupation_uri"].unique():

    required = analyzer.get_required_skills(uri)

    assert required, (
        f"No requirements for {uri}"
    )

    requirements[uri] = required


# 5. Weighted occupational coverage

def calculate_coverage(skill_ids, required):

    total_weight = 0

    matched_weight = 0

    matched_count = 0

    for item in required:

        weight = (
            2 if item["importance"] == "essential"
            else 1
        )

        total_weight += weight

        if item["skill_uri"] in skill_ids:

            matched_weight += weight

            matched_count += 1

    coverage = (
        matched_weight / total_weight * 100
        if total_weight else 0
    )

    return round(coverage, 2), matched_count


# 6. Apply the preliminary crosswalk

results = []

evidence_records = []


for i, student in enumerate(
    students.itertuples(index=False)
):

    phrases = split_fields(
        student.technical_skills,
        student.programming_languages,
        student.soft_skills
    )

    role = student.target_role

    uri = student.occupation_uri

    required = requirements[uri]

    assert len(required) == student.required_competencies

    valid_ids = {
        item["skill_uri"]
        for item in required
    }

    equivalent_ids = set()

    related_ids = set()

    equivalent_phrases = set()

    related_phrases = set()


    for phrase in phrases:

        key = (role, uri, phrase)

        direct = (
            equivalent_index.get(key, set())
            & valid_ids
        )

        related = (
            related_index.get(key, set())
            & valid_ids
        )

        equivalent_ids.update(direct)

        related_ids.update(related)

        if direct:
            equivalent_phrases.add(phrase)

        if related:
            related_phrases.add(phrase)


        for skill_uri in sorted(direct):

            evidence_records.append({

                "student_id": student.student_id,

                "target_role": role,

                "student_phrase": phrase,

                "esco_uri": skill_uri,

                "mapping_type": "Equivalent",

                "independently_validated": False
            })


        for skill_uri in sorted(related):

            evidence_records.append({

                "student_id": student.student_id,

                "target_role": role,

                "student_phrase": phrase,

                "esco_uri": skill_uri,

                "mapping_type": "Related",

                "independently_validated": False
            })


    # Related competencies must not be
    # counted as equivalent evidence.

    related_only = (
        related_ids - equivalent_ids
    )

    candidate_inclusive = (
        equivalent_ids | related_only
    )


    strict_coverage, strict_count = (
        calculate_coverage(
            equivalent_ids,
            required
        )
    )

    related_coverage, related_count = (
        calculate_coverage(
            candidate_inclusive,
            required
        )
    )

    phrase_count = len(phrases)

    resolved_phrase_count = len(
        equivalent_phrases | related_phrases
    )


    results.append({

        "student_id": student.student_id,

        "target_role": role,

        "esco_occupation":
            student.esco_occupation,

        "required_competencies":
            len(required),

        "student_phrase_count":
            phrase_count,

        "equivalent_phrase_count":
            len(equivalent_phrases),

        "related_only_phrase_count":
            len(
                related_phrases
                - equivalent_phrases
            ),

        "unresolved_phrase_count":
            phrase_count - resolved_phrase_count,

        "strict_phrase_mapping_rate": (
            len(equivalent_phrases)
            / phrase_count * 100
            if phrase_count else None
        ),

        "candidate_phrase_mapping_rate": (
            resolved_phrase_count
            / phrase_count * 100
            if phrase_count else None
        ),

        "v1_coverage":
            student.v1_combined_coverage,

        "v2_direct_coverage":
            student.v2_direct_combined_coverage,

        "v2_candidate_coverage":
            student.v2_candidate_combined_coverage,

        "crosswalk_strict_coverage":
            strict_coverage,

        "crosswalk_candidate_coverage":
            related_coverage,

        "crosswalk_equivalent_count":
            strict_count,

        "crosswalk_related_only_count":
            len(related_only),

        "crosswalk_candidate_count":
            related_count,

        "strict_difference_vs_v1_pp":
            round(
                strict_coverage
                - student.v1_combined_coverage,
                2
            ),

        "strict_difference_vs_v2_pp":
            round(
                strict_coverage
                - student.v2_direct_combined_coverage,
                2
            ),

        "candidate_difference_vs_v2_pp":
            round(
                related_coverage
                - student.v2_candidate_combined_coverage,
                2
            )
    })


    if (i + 1) % 50 == 0:

        print(
            f"Processed {i + 1}/{len(students)}",
            flush=True
        )


# 7. Validate results

df = pd.DataFrame(results)

assert len(df) == len(students)

assert (
    df["crosswalk_strict_coverage"]
    <= df["crosswalk_candidate_coverage"]
).all()

assert (
    df["crosswalk_equivalent_count"]
    <= df["required_competencies"]
).all()

assert (
    df["crosswalk_candidate_count"]
    <= df["required_competencies"]
).all()

assert (

    df["equivalent_phrase_count"]

    + df["related_only_phrase_count"]

    + df["unresolved_phrase_count"]

    == df["student_phrase_count"]

).all()


coverage_columns = [

    "v1_coverage",

    "v2_direct_coverage",

    "v2_candidate_coverage",

    "crosswalk_strict_coverage",

    "crosswalk_candidate_coverage"
]

for column in coverage_columns:

    assert df[column].between(
        0, 100
    ).all()


# 8. Occupation-level results

role_summary = df.groupby(
    "target_role"
).agg(

    students=("student_id", "count"),

    v1_coverage=("v1_coverage", "mean"),

    v2_coverage=(
        "v2_direct_coverage", "mean"
    ),

    crosswalk_strict_coverage=(
        "crosswalk_strict_coverage", "mean"
    ),

    crosswalk_candidate_coverage=(
        "crosswalk_candidate_coverage", "mean"
    ),

    strict_phrase_mapping_rate=(
        "strict_phrase_mapping_rate", "mean"
    ),

    candidate_phrase_mapping_rate=(
        "candidate_phrase_mapping_rate", "mean"
    )

).reset_index().round(4)


# 9. Overall summary

summary = {

    "evaluated_profiles": len(df),

    "occupations":
        df["target_role"].nunique(),

    "reviewed_crosswalk_records":
        len(crosswalk),

    "equivalent_mappings": int(
        (crosswalk["review_decision"]
         == "Equivalent").sum()
    ),

    "related_mappings": int(
        (crosswalk["review_decision"]
         == "Related").sum()
    ),

    "unsupported_mappings": int(
        (crosswalk["review_decision"]
         == "Not supported").sum()
    ),

    "v1_mean_coverage":
        df["v1_coverage"].mean(),

    "v2_mean_direct_coverage":
        df["v2_direct_coverage"].mean(),

    "v2_mean_candidate_coverage":
        df["v2_candidate_coverage"].mean(),

    "crosswalk_mean_strict_coverage":
        df["crosswalk_strict_coverage"].mean(),

    "crosswalk_mean_candidate_coverage":
        df["crosswalk_candidate_coverage"].mean(),

    "mean_strict_phrase_mapping_rate":
        df["strict_phrase_mapping_rate"].mean(),

    "mean_candidate_phrase_mapping_rate":
        df["candidate_phrase_mapping_rate"].mean(),

    "strict_improvement_vs_v2_pp":
        df["strict_difference_vs_v2_pp"].mean(),

    "profiles_with_strict_increase": int(
        (df["strict_difference_vs_v2_pp"] > 0).sum()
    ),

    "profiles_with_strict_decrease": int(
        (df["strict_difference_vs_v2_pp"] < 0).sum()
    ),

    "profiles_with_no_strict_change": int(
        (df["strict_difference_vs_v2_pp"] == 0).sum()
    ),

    "independent_mapping_validation": False,

    "student_proficiency_validated": False,

    "execution_time_seconds":
        time.perf_counter() - started
}


# 10. Save results without overwriting V2

df.to_csv(
    OUTPUT / "experiment_4_crosswalk_students.csv",
    index=False
)

role_summary.to_csv(
    OUTPUT / "experiment_4_crosswalk_roles.csv",
    index=False
)

pd.DataFrame([summary]).to_csv(
    OUTPUT / "experiment_4_crosswalk_summary.csv",
    index=False
)

pd.DataFrame(evidence_records).to_csv(
    OUTPUT / "experiment_4_crosswalk_evidence.csv",
    index=False
)


# 11. Display final results

print("\n" + "=" * 65)

print("RESULTS BY OCCUPATION")

print("=" * 65)

print(
    role_summary.to_string(index=False)
)

print("\nOVERALL RESULTS")

for key, value in summary.items():

    if isinstance(value, float):

        value = round(value, 4)

    print(key, ":", value)


print("\nConsistency checks: PASSED")

print("\nResults saved to:", OUTPUT)

print("\nEXPERIMENT 4 CROSSWALK COMPLETE")
