
import sys
import time
import sqlite3
import json
import math

import pandas as pd

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

from ai_engine.gap_analyzer_v2 import GapAnalyzerV2
from ai_engine.recommender_v2 import RecommendationEngineV2


DB_PATH = ROOT / "database" / "skillbridge.db"

RESULTS = ROOT / "results" / "version_2"

RESULTS.mkdir(parents=True, exist_ok=True)


print("=" * 65)
print("EXPERIMENT 5 V2 - RECOMMENDATION EVALUATION")
print("=" * 65)

started = time.perf_counter()

analyzer = GapAnalyzerV2()

recommender = RecommendationEngineV2()


# 1. Original controlled student scenarios

scenarios = [

    {
        "name": "Beginner Web Developer",
        "career": "web developer",
        "resume": "HTML, CSS, basic JavaScript",
        "courses": ["COMP 2680"],
        "weekly_hours": 5
    },

    {
        "name": "Intermediate Web Developer",
        "career": "web developer",
        "resume": (
            "HTML, CSS, JavaScript, SQL, "
            "Node.js, MongoDB, Git"
        ),
        "courses": [
            "COMP 2680",
            "COMP 3610",
            "COMP 4621"
        ],
        "weekly_hours": 10
    },

    {
        "name": "Software Developer",
        "career": "software developer",
        "resume": (
            "Python, Java, algorithms, "
            "software testing and Git"
        ),
        "courses": [
            "COMP 2230",
            "COMP 3520"
        ],
        "weekly_hours": 15
    },

    {
        "name": "Database Career",
        "career": "database administrator",
        "resume": (
            "SQL, MySQL, PostgreSQL, "
            "database design"
        ),
        "courses": ["COMP 3610"],
        "weekly_hours": 8
    },

    {
        "name": "Data Analyst",
        "career": "data analyst",
        "resume": (
            "Python, SQL, data analysis "
            "and problem solving"
        ),
        "courses": [
            "COMP 2230",
            "COMP 3610"
        ],
        "weekly_hours": 12
    },

    {
        "name": "Student Without Resume",
        "career": "web developer",
        "resume": "",
        "courses": [
            "COMP 2680",
            "COMP 3520"
        ],
        "weekly_hours": 6
    },

    {
        "name": "Student Without Course History",
        "career": "software developer",
        "resume": "Python, Java, SQL, Git",
        "courses": [],
        "weekly_hours": 10
    },

    {
        "name": "Limited Learning Time",
        "career": "web developer",
        "resume": "HTML and CSS",
        "courses": [],
        "weekly_hours": 2
    }
]


# 2. Additional edge cases

edge_scenarios = [

    {
        "name": "No Resume or Academic Evidence",
        "career": "web developer",
        "resume": "",
        "courses": [],
        "weekly_hours": 10
    },

    {
        "name": "Unknown Academic Course",
        "career": "software developer",
        "resume": "Python and Java",
        "courses": ["INVALID9999"],
        "weekly_hours": 5
    },

    {
        "name": "Duplicate Resume Skills",
        "career": "web developer",
        "resume": (
            "Python, Python, JavaScript, "
            "JavaScript, HTML, HTML"
        ),
        "courses": [],
        "weekly_hours": 10
    },

    {
        "name": "Semantic Evidence",
        "career": "web developer",
        "resume": (
            "Built responsive websites, "
            "created relational database tables, "
            "maintained source code repositories"
        ),
        "courses": [],
        "weekly_hours": 10
    },

    {
        "name": "One Hour Weekly Availability",
        "career": "database administrator",
        "resume": "SQL",
        "courses": [],
        "weekly_hours": 1
    },

    {
        "name": "High Weekly Availability",
        "career": "software developer",
        "resume": "Python and Git",
        "courses": [],
        "weekly_hours": 40
    }
]


for scenario in scenarios:

    scenario["scenario_group"] = "Original"

for scenario in edge_scenarios:

    scenario["scenario_group"] = "Edge case"


all_scenarios = scenarios + edge_scenarios


# 3. Occupation lookup

def find_occupation(career):

    with sqlite3.connect(DB_PATH) as conn:

        rows = conn.execute("""
            SELECT conceptUri, preferredLabel
            FROM esco_occupations
            WHERE LOWER(preferredLabel) = LOWER(?)
            ORDER BY conceptUri
        """, (career,)).fetchall()

    if len(rows) != 1:

        raise ValueError(
            f"Expected one exact occupation "
            f"for {career}, found {len(rows)}"
        )

    return {
        "conceptUri": rows[0][0],
        "preferredLabel": rows[0][1]
    }


results = []

recommendation_records = []

roadmap_records = []

skipped = []

failed_checks = []


# 4. Evaluate scenarios

for scenario in all_scenarios:

    print("\n" + "-" * 65)

    print("Evaluating:", scenario["name"])

    try:

        occupation = find_occupation(
            scenario["career"]
        )

        analysis_started = time.perf_counter()

        report = analyzer.analyze(
            resume_text=scenario["resume"],
            occupation_uri=occupation["conceptUri"],
            course_codes=scenario["courses"],
            use_semantic=True
        )

        analysis_seconds = (
            time.perf_counter() - analysis_started
        )

        groups = {

            "pending_verification":
                "Verify semantic match",

            "academic_only_skills":
                "Apply academic knowledge",

            "missing_skills":
                "Assess or develop competency"
        }

        expected_items = {}

        expected_types = {}

        for group, recommendation_type in groups.items():

            for item in report[group]:

                uri = item["skill_uri"]

                expected_items[uri] = item

                expected_types[uri] = recommendation_type

        expected_ids = set(expected_items)

        essential_ids = {

            uri

            for uri, item in expected_items.items()

            if item["importance"] == "essential"
        }

        matched_ids = {

            item["skill_uri"]

            for item in report["matched_skills"]
        }


        # 5. Generate recommendations and roadmap

        recommendation_started = time.perf_counter()

        output = recommender.generate(report)

        recommendations = output["recommendations"]

        roadmap = recommender.create_roadmap(
            recommendations,
            hours_per_week=scenario["weekly_hours"]
        )

        elapsed = (
            time.perf_counter()
            - recommendation_started
        )

        recommended_ids = {

            item["skill_uri"]

            for item in recommendations
        }

        relevant_ids = (
            expected_ids & recommended_ids
        )

        coverage = (

            len(relevant_ids) / len(expected_ids)

            if expected_ids else None
        )

        relevance = (

            len(relevant_ids) / len(recommended_ids)

            if recommended_ids else None
        )

        high_priority_ids = {

            item["skill_uri"]

            for item in recommendations

            if item["priority"] == "High"
        }

        essential_priority = (

            len(essential_ids & high_priority_ids)
            / len(essential_ids)

            if essential_ids else None
        )

        duplicate_count = (

            len(recommendations)
            - len(recommended_ids)
        )

        duplicate_rate = (

            duplicate_count / len(recommendations)

            if recommendations else 0
        )


        # 6. Recommendation type validation

        type_errors = sum(

            item["recommendation_type"]

            != expected_types.get(item["skill_uri"])

            for item in recommendations
        )

        type_accuracy = (

            1 - type_errors / len(recommendations)

            if recommendations else None
        )

        activity_rate = (

            sum(
                bool(item["practical_activity"].strip())
                for item in recommendations
            ) / len(recommendations)

            if recommendations else None
        )

        action_rate = (

            sum(
                bool(item["recommended_action"].strip())
                for item in recommendations
            ) / len(recommendations)

            if recommendations else None
        )

        resource_rate = (

            sum(
                bool(item["learning_resource"])
                for item in recommendations
            ) / len(recommendations)

            if recommendations else None
        )

        demand_records = sum(

            len(item["canadian_demand_evidence"])

            for item in recommendations
        )

        demand_skill_count = sum(

            bool(item["canadian_demand_evidence"])

            for item in recommendations
        )


        # 7. Check academic and Canadian evidence

        academic_errors = sum(

            item["academic_sources"]

            != expected_items.get(
                item["skill_uri"], {}
            ).get("academic_sources", [])

            for item in recommendations

            if item["recommendation_type"]
            == "Apply academic knowledge"
        )

        demand_weighting_disabled = (

            output["demand_weighting_enabled"] is False

            and all(

                item["demand_weighted_priority"] is False

                for item in recommendations
            )
        )

        duration_unvalidated = all(

            item["estimated_hours_validated"] is False

            for item in recommendations
        ) and roadmap["duration_validated"] is False

        matched_recommendations = len(

            matched_ids & recommended_ids
        )


        # 8. Validate weekly schedule

        weeks = roadmap["weeks"]

        schedule_violations = 0

        priority_violations = 0

        optional_started = False

        scheduled_total = 0

        scheduled_by_skill = Counter()

        expected_by_skill = Counter()

        for item in recommendations:

            expected_by_skill[

                (item["skill"], item["priority"])

            ] += item["estimated_hours"]


        for week in weeks:

            week_hours = sum(

                item["allocated_hours"]

                for item in week["activities"]
            )

            scheduled_total += week_hours

            if (

                week_hours > scenario["weekly_hours"]

                or week_hours != week["total_hours"]

                or week_hours <= 0
            ):

                schedule_violations += 1


            for item in week["activities"]:

                scheduled_by_skill[

                    (item["skill"], item["priority"])

                ] += item["allocated_hours"]

                if item["allocated_hours"] <= 0:

                    schedule_violations += 1

                if item["priority"] != "High":

                    optional_started = True

                elif optional_started:

                    priority_violations += 1

                roadmap_records.append({

                    "scenario": scenario["name"],

                    "scenario_group":
                        scenario["scenario_group"],

                    "week": week["week"],

                    **item
                })


        estimated_total = sum(

            item["estimated_hours"]

            for item in recommendations
        )

        expected_weeks = math.ceil(

            estimated_total / scenario["weekly_hours"]
        )

        schedule_compliance = (

            schedule_violations == 0

            and scheduled_total == estimated_total

            and roadmap["total_estimated_hours"]
            == estimated_total

            and scheduled_by_skill == expected_by_skill

            and roadmap["total_weeks"]
            == len(weeks)

            and len(weeks) == expected_weeks
        )


        # 9. Scenario-level validation

        checks = {

            "complete_recommendation_coverage":
                recommended_ids == expected_ids,

            "no_duplicate_recommendations":
                duplicate_count == 0,

            "essential_skills_prioritized":
                essential_ids == high_priority_ids,

            "correct_recommendation_types":
                type_errors == 0,

            "all_practical_activities_present":
                all(
                    item["practical_activity"].strip()
                    for item in recommendations
                ),

            "all_recommended_actions_present":
                all(
                    item["recommended_action"].strip()
                    for item in recommendations
                ),

            "academic_sources_preserved":
                academic_errors == 0,

            "demand_weighting_disabled":
                demand_weighting_disabled,

            "learning_durations_marked_unvalidated":
                duration_unvalidated,

            "matched_skills_excluded":
                matched_recommendations == 0,

            "schedule_compliance":
                schedule_compliance,

            "no_priority_violations":
                priority_violations == 0,

            "recommendation_count_consistency":
                output["total_recommendations"]
                == len(recommendations)
        }


        if scenario["name"] == "Unknown Academic Course":

            checks["unknown_course_reported"] = (

                "INVALID9999"
                in report["unresolved_courses"]
            )


        if scenario["name"] == "No Resume or Academic Evidence":

            checks["empty_profile_handled"] = (

                report["matched_count"] == 0

                and report["academic_only_count"] == 0
            )


        for check, passed in checks.items():

            if not passed:

                failed_checks.append({

                    "scenario": scenario["name"],

                    "failed_check": check
                })


        # 10. Store scenario results

        result = {

            "scenario": scenario["name"],

            "scenario_group":
                scenario["scenario_group"],

            "occupation":
                occupation["preferredLabel"],

            "weekly_hours":
                scenario["weekly_hours"],

            "identified_gaps":
                len(expected_ids),

            "recommendations":
                len(recommendations),

            "recommendation_coverage":
                coverage,

            "structural_relevance":
                relevance,

            "essential_skill_prioritization":
                essential_priority,

            "duplicate_rate":
                duplicate_rate,

            "recommendation_type_accuracy":
                type_accuracy,

            "practical_activity_rate":
                activity_rate,

            "recommended_action_rate":
                action_rate,

            "learning_resource_availability":
                resource_rate,

            "canadian_evidence_records":
                demand_records,

            "recommendations_with_canadian_evidence":
                demand_skill_count,

            "semantic_verification_count":
                report["pending_verification_count"],

            "academic_only_count":
                report["academic_only_count"],

            "missing_count":
                report["missing_count"],

            "schedule_compliance":
                schedule_compliance,

            "priority_order_violations":
                priority_violations,

            "matched_skill_recommendations":
                matched_recommendations,

            "learning_weeks":
                len(weeks),

            "estimated_learning_hours":
                estimated_total,

            "analysis_time_seconds":
                analysis_seconds,

            "execution_time_seconds":
                elapsed,

            "unresolved_courses":
                json.dumps(
                    report["unresolved_courses"]
                ),

            "checks_passed":
                sum(checks.values()),

            "total_checks":
                len(checks),

            "scenario_passed":
                all(checks.values())
        }

        results.append(result)


        for item in recommendations:

            recommendation_records.append({

                "scenario": scenario["name"],

                "scenario_group":
                    scenario["scenario_group"],

                "skill": item["skill"],

                "skill_uri": item["skill_uri"],

                "importance": item["importance"],

                "priority": item["priority"],

                "recommendation_type":
                    item["recommendation_type"],

                "recommended_action":
                    item["recommended_action"],

                "practical_activity":
                    item["practical_activity"],

                "learning_resource":
                    item["learning_resource"],

                "estimated_hours":
                    item["estimated_hours"],

                "canadian_evidence_count":
                    len(item["canadian_demand_evidence"]),

                "canadian_demand_evidence":
                    json.dumps(
                        item["canadian_demand_evidence"]
                    ),

                "academic_sources":
                    json.dumps(
                        item["academic_sources"]
                    )
            })


        print("Identified gaps:", len(expected_ids))

        print("Recommendations:", len(recommendations))

        print("Coverage:", coverage)

        print("Relevance:", relevance)

        print("Type accuracy:", type_accuracy)

        print("Schedule compliant:", schedule_compliance)

        print(
            "Checks passed:",
            sum(checks.values()),
            "/",
            len(checks)
        )

        print(
            "Scenario:",
            "PASS" if all(checks.values()) else "FAIL"
        )


    except Exception as error:

        skipped.append({

            "scenario": scenario["name"],

            "scenario_group":
                scenario["scenario_group"],

            "error": str(error)
        })

        print("SCENARIO ERROR:", error)


# 11. Save detailed results

df = pd.DataFrame(results)

df.to_csv(
    RESULTS / "experiment_5_v2_results.csv",
    index=False
)

pd.DataFrame(
    recommendation_records
).to_csv(
    RESULTS / "experiment_5_v2_recommendations.csv",
    index=False
)

pd.DataFrame(
    roadmap_records
).to_csv(
    RESULTS / "experiment_5_v2_roadmaps.csv",
    index=False
)

pd.DataFrame(
    skipped,
    columns=[
        "scenario",
        "scenario_group",
        "error"
    ]
).to_csv(
    RESULTS / "experiment_5_v2_skipped.csv",
    index=False
)

pd.DataFrame(
    failed_checks,
    columns=[
        "scenario",
        "failed_check"
    ]
).to_csv(
    RESULTS / "experiment_5_v2_failed_checks.csv",
    index=False
)


if df.empty:

    raise RuntimeError(
        "No student scenarios evaluated."
    )


# 12. Summary by scenario group

def summarize(data, group, planned):

    total_checks = int(
        data["total_checks"].sum()
    )

    passed_checks = int(
        data["checks_passed"].sum()
    )

    return {

        "scenario_group": group,

        "planned_scenarios": planned,

        "evaluated_scenarios": len(data),

        "passed_scenarios":
            int(data["scenario_passed"].sum()),

        "skipped_scenarios":
            planned - len(data),

        "total_recommendations":
            int(data["recommendations"].sum()),

        "mean_recommendation_coverage":
            data["recommendation_coverage"].mean(),

        "mean_structural_relevance":
            data["structural_relevance"].mean(),

        "mean_essential_prioritization":
            data["essential_skill_prioritization"].mean(),

        "mean_duplicate_rate":
            data["duplicate_rate"].mean(),

        "mean_recommendation_type_accuracy":
            data["recommendation_type_accuracy"].mean(),

        "mean_practical_activity_rate":
            data["practical_activity_rate"].mean(),

        "mean_learning_resource_availability":
            data["learning_resource_availability"].mean(),

        "schedule_compliance_rate":
            data["schedule_compliance"].mean(),

        "total_priority_violations":
            int(data["priority_order_violations"].sum()),

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "check_pass_rate":
            passed_checks / total_checks
            if total_checks else None,

        "mean_execution_time":
            data["execution_time_seconds"].mean(),

        "mean_analysis_time":
            data["analysis_time_seconds"].mean(),

        "independent_quality_validated": False,

        "learning_duration_validated": False,

        "official_curriculum_verified": False
    }


summary = [

    summarize(
        df[df["scenario_group"] == "Original"],
        "Original",
        len(scenarios)
    ),

    summarize(
        df[df["scenario_group"] == "Edge case"],
        "Edge case",
        len(edge_scenarios)
    ),

    summarize(
        df,
        "Overall",
        len(all_scenarios)
    )
]


summary_df = pd.DataFrame(summary)

summary_df.to_csv(

    RESULTS / "experiment_5_v2_summary.csv",

    index=False
)


# 13. Compare original scenarios against V1

v1_path = ROOT / "results" / "experiment_5_results.csv"

if v1_path.exists():

    v1 = pd.read_csv(v1_path)

    v2 = df[
        df["scenario_group"] == "Original"
    ]

    comparison = v1.merge(

        v2,

        on="scenario",

        suffixes=("_v1", "_v2"),

        how="inner"
    )

    comparison.to_csv(

        RESULTS / "experiment_5_v2_comparison.csv",

        index=False
    )

    print(
        "\nV1/V2 comparable scenarios:",
        len(comparison)
    )


# 14. Final experimental output

print("\n" + "=" * 65)

print("FINAL EXPERIMENT 5 V2 RESULTS")

print("=" * 65)

for key, value in summary[-1].items():

    print(key, ":", value)

print(
    "\nTotal execution seconds:",
    round(time.perf_counter() - started, 4)
)

print("\nResults saved to:", RESULTS)

if skipped or failed_checks:

    print("\nEXPERIMENT COMPLETED WITH ISSUES")

    raise SystemExit(1)

else:

    print("\nALL SCENARIOS PASSED")

    print("EXPERIMENT 5 V2 COMPLETE")
