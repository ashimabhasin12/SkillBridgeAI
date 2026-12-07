
import sys
import sqlite3
import time
import pandas as pd

from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ai_engine"))

from gap_analyzer import GapAnalyzer
from backend.employer import extract_technologies

DB_PATH = ROOT / "database" / "skillbridge.db"

RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

started = time.perf_counter()

print("=" * 60)
print("EXPERIMENT 3: ACADEMIC-INDUSTRY ALIGNMENT")
print("=" * 60)


# 1. Load university and employer data

with sqlite3.connect(DB_PATH) as conn:

    courses = pd.read_sql_query("""
        SELECT course_code,
               course_name,
               competencies
        FROM university_courses
    """, conn)

    jobs = pd.read_sql_query("""
        SELECT job_title,
               job_advertisement,
               required_skills
        FROM employer_jobs
    """, conn)


print("University courses:", len(courses))
print("Job advertisements:", len(jobs))

if courses.empty or jobs.empty:
    raise RuntimeError(
        "University or employer dataset is empty."
    )


# 2. Map academic competencies

academic_mapping = defaultdict(list)

for course in courses.itertuples():

    competencies = extract_technologies(
        str(course.competencies or "")
    )

    for skill in competencies:

        academic_mapping[skill].append(
            course.course_code
        )

print(
    "Mapped academic competencies:",
    len(academic_mapping)
)


# 3. Calculate industry skill demand

industry_counter = Counter()

for job in jobs.itertuples():

    required = (
        ""
        if pd.isna(job.required_skills)
        else str(job.required_skills)
    )

    advertisement = (
        ""
        if pd.isna(job.job_advertisement)
        else str(job.job_advertisement)
    )

    text = required + " " + advertisement

    extracted = extract_technologies(text)

    industry_counter.update(set(extracted))


# 4. Compare academic and industry knowledge

alignment = []

for skill, count in industry_counter.most_common():

    supporting_courses = academic_mapping.get(
        skill, []
    )

    covered = bool(supporting_courses)

    demand = count / len(jobs) * 100

    alignment.append({
        "skill": skill,
        "job_advertisements": count,
        "industry_demand_percentage":
            round(demand, 2),
        "academic_coverage": covered,
        "supporting_courses":
            ", ".join(supporting_courses),
        "status":
            "Covered" if covered
            else "Potential gap"
    })

alignment_df = pd.DataFrame(alignment)

if alignment_df.empty:
    raise RuntimeError(
        "No industry competencies were extracted."
    )

alignment_df.to_csv(
    RESULTS / "experiment_3_skill_alignment.csv",
    index=False
)


# 5. Calculate academic coverage metrics

covered = alignment_df[
    alignment_df["academic_coverage"]
]

gaps = alignment_df[
    ~alignment_df["academic_coverage"]
]

coverage = (
    len(covered) / len(alignment_df) * 100
)

total_mentions = alignment_df[
    "job_advertisements"
].sum()

covered_mentions = covered[
    "job_advertisements"
].sum()

weighted_coverage = (
    covered_mentions / total_mentions * 100
    if total_mentions else 0
)

print("\nACADEMIC-INDUSTRY ALIGNMENT")

print("Industry competencies:",
      len(alignment_df))

print("Covered competencies:",
      len(covered))

print("Potential competency gaps:",
      len(gaps))

print("Academic coverage:",
      round(coverage, 2), "%")

print("Demand-weighted coverage:",
      round(weighted_coverage, 2), "%")


# 6. Evaluate ESCO occupational alignment

print("\nEvaluating ESCO occupations...")

analyzer = GapAnalyzer()

academic_uris = set()

for course in courses.itertuples():

    if pd.isna(course.competencies):
        continue

    extracted = analyzer.extractor.extract(
        str(course.competencies)
    )

    for item in extracted:

        if (
            item.get("skill_uri")
            and not item.get("ambiguous")
        ):

            academic_uris.add(
                item["skill_uri"]
            )


target_queries = [
    "web developer",
    "software developer",
    "database",
    "software tester",
    "data analyst"
]

occupation_results = []

seen = set()

for query in target_queries:

    occupations = analyzer.search_occupations(
        query
    )

    for occupation in occupations[:5]:

        uri = occupation["conceptUri"]

        if uri in seen:
            continue

        seen.add(uri)

        required = analyzer.get_required_skills(uri)

        if not required:
            continue

        matched = [
            skill for skill in required
            if skill["skill_uri"] in academic_uris
        ]

        essential = [
            skill for skill in required
            if skill["importance"] == "essential"
        ]

        essential_matched = [
            skill for skill in essential
            if skill["skill_uri"] in academic_uris
        ]

        overall_coverage = (
            len(matched) / len(required) * 100
        )

        essential_coverage = (
            len(essential_matched)
            / len(essential) * 100
            if essential else None
        )

        occupation_results.append({
            "occupation":
                occupation["preferredLabel"],
            "occupation_uri": uri,
            "required_competencies": len(required),
            "covered_competencies": len(matched),
            "unmapped_competencies":
                len(required) - len(matched),
            "overall_coverage":
                round(overall_coverage, 2),
            "essential_coverage":
                round(essential_coverage, 2)
                if essential_coverage is not None
                else None
        })


occupation_df = pd.DataFrame(
    occupation_results
)

occupation_df.to_csv(
    RESULTS / "experiment_3_occupation_alignment.csv",
    index=False
)


# 7. Export highest-demand potential gaps

top_gaps = gaps.sort_values(
    "job_advertisements",
    ascending=False
)

top_gaps.to_csv(
    RESULTS / "experiment_3_priority_gaps.csv",
    index=False
)

print("\nTOP POTENTIAL CURRICULUM GAPS")

print(
    top_gaps[
        [
            "skill",
            "job_advertisements",
            "industry_demand_percentage"
        ]
    ].head(15).to_string(index=False)
)


# 8. Export experiment summary

elapsed = time.perf_counter() - started

summary = {
    "university_courses": len(courses),
    "job_advertisements": len(jobs),
    "industry_competencies": len(alignment_df),
    "covered_competencies": len(covered),
    "potential_gaps": len(gaps),
    "academic_coverage_percentage":
        round(coverage, 2),
    "demand_weighted_coverage_percentage":
        round(weighted_coverage, 2),
    "occupations_evaluated":
        len(occupation_results),
    "execution_time_seconds":
        round(elapsed, 4)
}

pd.DataFrame([summary]).to_csv(
    RESULTS / "experiment_3_summary.csv",
    index=False
)


print("\nFINAL EXPERIMENT SUMMARY")

for key, value in summary.items():
    print(key, ":", value)

print("\nResults exported successfully.")

print("EXPERIMENT 3 COMPLETE")
