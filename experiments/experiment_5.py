
import sys
import time
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from gap_analyzer import GapAnalyzer
from recommender import RecommendationEngine

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

print("=" * 60)
print("EXPERIMENT 5: RECOMMENDATION EVALUATION")
print("=" * 60)

analyzer = GapAnalyzer()
recommender = RecommendationEngine()


# 1. Controlled student scenarios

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


# 2. Evaluate recommendation functionality

results = []
recommendation_records = []

for scenario in scenarios:

    print("\nEvaluating:", scenario["name"])

    occupations = analyzer.search_occupations(
        scenario["career"]
    )

    exact = [
        item for item in occupations
        if item["preferredLabel"].casefold()
        == scenario["career"].casefold()
    ]

    if not exact:

        print("Exact occupation unavailable. Skipping.")
        continue

    occupation = exact[0]

    report = analyzer.analyze(
        scenario["resume"],
        occupation["conceptUri"],
        scenario["courses"]
    )

    expected = (
        report["missing_skills"]
        + report["academic_only_skills"]
    )

    expected_ids = {
        item["skill_uri"]
        for item in expected
    }

    essential_ids = {
        item["skill_uri"]
        for item in expected
        if item["importance"] == "essential"
    }

    started = time.perf_counter()

    recommendations = recommender.generate(
        report
    )

    roadmap = recommender.create_roadmap(
        recommendations,
        weekly_hours=scenario["weekly_hours"]
    )

    elapsed = time.perf_counter() - started

    recommended_ids = {
        item["skill_uri"]
        for item in recommendations
    }

    relevant_ids = (
        recommended_ids & expected_ids
    )

    # Recommendation coverage

    coverage = (
        len(relevant_ids) / len(expected_ids)
        if expected_ids else None
    )

    # Structural relevance

    relevance = (
        len(relevant_ids) / len(recommended_ids)
        if recommended_ids else None
    )

    # Essential skill prioritization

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

    # Duplicate recommendations

    duplicate_count = (
        len(recommendations)
        - len(recommended_ids)
    )

    duplicate_rate = (
        duplicate_count / len(recommendations)
        if recommendations else 0
    )

    # Weekly schedule compliance

    violations = 0
    scheduled_total = 0

    for week, items in roadmap.items():

        scheduled = sum(
            item["scheduled_hours"]
            for item in items
        )

        scheduled_total += scheduled

        if scheduled > scenario["weekly_hours"]:
            violations += 1

    estimated_total = sum(
        item["estimated_hours"]
        for item in recommendations
    )

    schedule_compliance = (
        violations == 0
        and scheduled_total == estimated_total
    )

    # Check scheduling order

    optional_started = False
    priority_violations = 0

    for items in roadmap.values():

        for item in items:

            if item["priority"] != "High":
                optional_started = True

            elif optional_started:
                priority_violations += 1

    result = {
        "scenario": scenario["name"],
        "occupation": occupation["preferredLabel"],
        "weekly_hours": scenario["weekly_hours"],
        "identified_gaps": len(expected_ids),
        "recommendations": len(recommendations),
        "recommendation_coverage": coverage,
        "structural_relevance": relevance,
        "essential_skill_prioritization":
            essential_priority,
        "duplicate_rate": duplicate_rate,
        "schedule_compliance": schedule_compliance,
        "priority_order_violations":
            priority_violations,
        "learning_weeks": len(roadmap),
        "estimated_learning_hours": estimated_total,
        "execution_time_seconds": elapsed
    }

    results.append(result)

    for item in recommendations:

        recommendation_records.append({
            "scenario": scenario["name"],
            "skill": item["skill"],
            "skill_uri": item["skill_uri"],
            "priority": item["priority"],
            "action": item["action"],
            "practical_task": item["practical_task"],
            "resource_url": item["resource_url"],
            "estimated_hours":
                item["estimated_hours"]
        })

    print("Identified gaps:", len(expected_ids))
    print("Recommendations:", len(recommendations))
    print("Coverage:", coverage)
    print("Relevance:", relevance)
    print("Schedule compliant:", schedule_compliance)


# 3. Save experimental results

df = pd.DataFrame(results)

if df.empty:
    raise RuntimeError("No scenarios evaluated.")

df.to_csv(
    RESULTS / "experiment_5_results.csv",
    index=False
)

pd.DataFrame(recommendation_records).to_csv(
    RESULTS / "experiment_5_recommendations.csv",
    index=False
)


# 4. Calculate overall results

summary = {
    "total_scenarios": len(scenarios),
    "evaluated_scenarios": len(df),
    "mean_recommendation_coverage":
        df["recommendation_coverage"].mean(),
    "mean_structural_relevance":
        df["structural_relevance"].mean(),
    "mean_essential_prioritization":
        df["essential_skill_prioritization"].mean(),
    "mean_duplicate_rate":
        df["duplicate_rate"].mean(),
    "schedule_compliance_rate":
        df["schedule_compliance"].mean(),
    "total_priority_violations":
        df["priority_order_violations"].sum(),
    "mean_execution_time":
        df["execution_time_seconds"].mean()
}

pd.DataFrame([summary]).to_csv(
    RESULTS / "experiment_5_summary.csv",
    index=False
)

print("\nFINAL EXPERIMENT RESULTS")
print("=" * 60)

for key, value in summary.items():
    print(key, ":", value)

print("\nEXPERIMENT 5 COMPLETE")
