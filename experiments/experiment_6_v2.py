
import json
import time
import statistics
import urllib.request
import urllib.error

import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results" / "version_2"

RESULTS.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://127.0.0.1:8000"

results = []


def test(
    name,
    path,
    method="GET",
    payload=None,
    expected=200,
    validator=None
):

    started = time.perf_counter()

    status = None
    data = {}
    error_message = ""

    try:

        body = (
            json.dumps(payload).encode("utf-8")
            if payload is not None
            else None
        )

        request = urllib.request.Request(
            BASE_URL + path,
            data=body,
            headers={
                "Content-Type": "application/json"
            },
            method=method
        )

        try:

            with urllib.request.urlopen(
                request, timeout=300
            ) as response:

                status = response.status

                data = json.loads(
                    response.read()
                )

        except urllib.error.HTTPError as error:

            status = error.code

            data = json.loads(
                error.read()
            )

        passed = status == expected

        if not passed:

            error_message = str(data)[:500]

        elif validator:

            passed = bool(validator(data))

            if not passed:

                error_message = (
                    "Response validation failed."
                )

    except Exception as error:

        passed = False

        error_message = str(error)

    elapsed = time.perf_counter() - started

    results.append({
        "test": name,
        "endpoint": path,
        "expected_status": expected,
        "actual_status": status,
        "passed": passed,
        "response_time_seconds":
            round(elapsed, 4),
        "error": error_message
    })

    print(
        name,
        "|", "PASS" if passed else "FAIL",
        "|", round(elapsed, 4), "seconds",
        flush=True
    )

    if not passed:

        print("  Error:", error_message)

    return data


print("=" * 65)
print("EXPERIMENT 6 V2 - SYSTEM VALIDATION")
print("=" * 65)


# 1. Backend availability

test(
    "Backend connectivity",
    "/api/health",
    validator=lambda d:
        d.get("backend") == "Connected"
)

test(
    "Version 2 status",
    "/api/v2/status",
    validator=lambda d:
        d.get("version") == "2.0"
)

test(
    "Demand weighting disabled",
    "/api/v2/status",
    validator=lambda d:
        d.get("demand_weighting_enabled") is False
)

test(
    "Curriculum verification status",
    "/api/v2/status",
    validator=lambda d:
        d.get("official_curriculum_verified") is False
)


# 2. Canadian labour market validation

test(
    "Canadian dataset statistics",
    "/api/canada/statistics",
    validator=lambda d:
        d.get("total_records") == 80
)

test(
    "Canadian competency categories",
    "/api/canada/statistics",
    validator=lambda d:
        len(d.get("categories", {})) == 4
)

test(
    "Canadian reporting period",
    "/api/canada/statistics",
    validator=lambda d:
        d.get("reporting_days") == 365
)

test(
    "Canadian filter status",
    "/api/canada/statistics",
    validator=lambda d:
        d.get("filter_status")
        == "Pending confirmation"
)


categories = [
    "Hard%20Skill",
    "Software%20Skill",
    "Socio-Emotional%20Skill",
    "Certification"
]

for category in categories:

    test(
        "Category retrieval: "
        + category.replace("%20", " "),

        "/api/canada/skills?category="
        + category,

        validator=lambda d, c=category:
            len(d.get("skills", [])) == 20
            and all(
                item["category"]
                == c.replace("%20", " ")
                for item in d["skills"]
            )
    )


test(
    "Canadian skill retrieval limit",
    "/api/canada/skills?limit=5",
    validator=lambda d:
        len(d.get("skills", [])) == 5
)

test(
    "Invalid Canadian category",
    "/api/canada/skills?category=Invalid",
    expected=400
)

test(
    "Invalid retrieval limit",
    "/api/canada/skills?limit=0",
    expected=422
)

test(
    "Canadian competency retrieval",
    "/api/canada/competencies",
    validator=lambda d:
        d.get("total", 0) > 0
        and d["total"] == len(d["competencies"])
)

test(
    "Canadian student analysis",
    "/api/canada/analyze",
    method="POST",
    payload={
        "skills": [
            "Python",
            "JavaScript",
            "SQL",
            "CSS",
            "Git"
        ]
    },
    validator=lambda d:
        d.get("matched_count", 0) > 0
        and d.get("demand_weighted_coverage") is None
)

test(
    "Reject malformed skill list",
    "/api/canada/analyze",
    method="POST",
    payload={
        "skills": "Python"
    },
    expected=422
)


# 3. Occupation retrieval

occupations = test(
    "Occupation search",
    "/api/occupations?query=web%20developer",
    validator=lambda d:
        isinstance(d, list)
        and len(d) > 0
)

occupation_uri = None

if isinstance(occupations, list):

    exact = [
        item
        for item in occupations
        if item["preferredLabel"].casefold()
        == "web developer"
    ]

    if len(exact) == 1:

        occupation_uri = exact[0]["conceptUri"]


# 4. Competency and recommendation validation

sample = {
    "resume_text":
        "Python, JavaScript, HTML, CSS, SQL, Git",

    "occupation_uri":
        occupation_uri or "invalid-occupation",

    "course_codes": [
        "COMP2680",
        "COMP3520",
        "COMP3610"
    ],

    "use_semantic": False,

    "hours_per_week": 10
}


def valid_gap_report(data):

    report = data["gap_report"]

    groups = [
        report["matched_skills"],
        report["academic_only_skills"],
        report["pending_verification"],
        report["missing_skills"]
    ]

    identifiers = [
        item["skill_uri"]
        for group in groups
        for item in group
    ]

    return (
        report["total_required_skills"] > 0

        and len(identifiers)
        == report["total_required_skills"]

        and len(set(identifiers))
        == len(identifiers)

        and 0 <= report["resume_match_score"]
        <= report["combined_coverage_score"]
        <= report["candidate_inclusive_coverage"]
        <= 100
    )


def valid_recommendations(data):

    report = data["gap_report"]

    rec = data["recommendations"]

    items = rec["recommendations"]

    expected = {
        item["skill_uri"]
        for group in [
            report["missing_skills"],
            report["academic_only_skills"],
            report["pending_verification"]
        ]
        for item in group
    }

    identifiers = [
        item["skill_uri"]
        for item in items
    ]

    return (

        rec["total_recommendations"] == len(items)

        and len(identifiers)
        == len(set(identifiers))

        and set(identifiers) == expected

        and rec["demand_weighting_enabled"] is False

        and all(
            bool(item["practical_activity"])
            for item in items
        )
    )


def valid_roadmap(data):

    roadmap = data["priority_roadmap"]

    weeks = roadmap["weeks"]

    return (

        roadmap["total_weeks"] == len(weeks)

        and all(
            0 < week["total_hours"] <= 10
            for week in weeks
        )

        and sum(
            week["total_hours"]
            for week in weeks
        ) == roadmap["total_estimated_hours"]

        and all(
            sum(
                item["allocated_hours"]
                for item in week["activities"]
            ) == week["total_hours"]
            for week in weeks
        )
    )


test(
    "V2 competency classification",
    "/api/v2/analyze",
    method="POST",
    payload=sample,
    validator=valid_gap_report
)

test(
    "V2 recommendation consistency",
    "/api/v2/analyze",
    method="POST",
    payload=sample,
    validator=valid_recommendations
)

test(
    "V2 learning roadmap",
    "/api/v2/analyze",
    method="POST",
    payload=sample,
    validator=valid_roadmap
)

test(
    "V2 semantic candidate analysis",
    "/api/v2/analyze",
    method="POST",
    payload={
        **sample,
        "resume_text":
            "Built responsive websites, "
            "created relational database tables",
        "use_semantic": True
    },
    validator=valid_gap_report
)

test(
    "Unknown occupation rejection",
    "/api/v2/analyze",
    method="POST",
    payload={
        **sample,
        "occupation_uri":
            "invalid-occupation"
    },
    expected=400
)

test(
    "Invalid study hours rejection",
    "/api/v2/analyze",
    method="POST",
    payload={
        **sample,
        "hours_per_week": 0
    },
    expected=422
)

test(
    "Missing occupation identifier",
    "/api/v2/analyze",
    method="POST",
    payload={
        "resume_text": "Python"
    },
    expected=422
)


# 5. Knowledge retrieval validation

test(
    "V2 RAG retrieval",
    "/api/v2/retrieve",
    method="POST",
    payload={
        "question":
            "What Python and SQL competencies "
            "should I develop?",
        "career": "web developer",
        "occupation_uri": occupation_uri,
        "course_codes": ["COMP2680"]
    },
    validator=lambda d:
        bool(d.get("formatted_evidence"))
        and isinstance(d.get("context"), dict)
        and bool(
            d["context"].get("occupation_verified")
        )
        and len(
            d["context"].get("required_skills", [])
        ) > 0
)

test(
    "RAG empty question rejection",
    "/api/v2/retrieve",
    method="POST",
    payload={
        "question": "",
        "career": "web developer"
    },
    expected=422
)

test(
    "Unsupported LLM rejection",
    "/api/v2/assistant",
    method="POST",
    payload={
        **sample,
        "question": "What should I learn?",
        "model": "invalid-model"
    },
    expected=400
)


# 6. Assessment validation

test(
    "Practical assessment retrieval",
    "/api/v2/assessments",
    validator=lambda d:
        len(d.get("tasks", [])) == 5
)


assessment_cases = [

    ("python", "24, 36, 40", True),

    ("python", "12, 18, 20", False),

    ("javascript", "6, 12, 18", True),

    ("javascript", "2, 4, 6", False),

    ("html", "<main>", True),

    ("html", "<footer>", False),

    ("git", "git switch -c feature", True),

    ("git", "git status", False)
]


for skill, answer, expected_pass in assessment_cases:

    test(
        "Assessment " + skill
        + " expected "
        + str(expected_pass),

        "/api/v2/assessments/submit",

        method="POST",

        payload={
            "skill": skill,
            "answer": answer
        },

        validator=lambda d, p=expected_pass:
            d.get("passed") is p
            and d.get("score")
            == (100 if p else 0)
    )


test(
    "Unsupported assessment rejection",
    "/api/v2/assessments/submit",
    method="POST",
    payload={
        "skill": "invalid-skill",
        "answer": "test"
    },
    expected=400
)

test(
    "SQL execution isolation",
    "/api/v2/assessments/submit",
    method="POST",
    payload={
        "skill": "sql",
        "answer":
            "SELECT name FROM students"
    },
    expected=403
)

test(
    "Empty assessment answer rejection",
    "/api/v2/assessments/submit",
    method="POST",
    payload={
        "skill": "python",
        "answer": ""
    },
    expected=422
)


# 7. Repeated API performance

for i in range(10):

    test(
        f"Canadian API performance trial {i + 1}",
        "/api/canada/statistics",
        validator=lambda d:
            d.get("total_records") == 80
    )


# 8. Save all experimental results

df = pd.DataFrame(results)

df.to_csv(
    RESULTS / "experiment_6_v2_results.csv",
    index=False
)

passed = int(df["passed"].sum())

failed = len(df) - passed

times = df[
    "response_time_seconds"
].tolist()

summary = {

    "total_tests": len(df),

    "passed_tests": passed,

    "failed_tests": failed,

    "test_pass_rate":
        round(passed / len(df) * 100, 4),

    "mean_response_time_seconds":
        statistics.mean(times),

    "median_response_time_seconds":
        statistics.median(times),

    "maximum_response_time_seconds":
        max(times),

    "full_llm_generation_tested": False,

    "browser_testing_performed": False,

    "official_curriculum_verified": False
}

pd.DataFrame([summary]).to_csv(
    RESULTS / "experiment_6_v2_summary.csv",
    index=False
)

df.loc[~df["passed"]].to_csv(
    RESULTS / "experiment_6_v2_failed_tests.csv",
    index=False
)


print("\n" + "=" * 65)
print("FINAL VERSION 2 SYSTEM VALIDATION")
print("=" * 65)

for key, value in summary.items():

    print(key, ":", value)

print("\nResults saved to:", RESULTS)

print("\nEXPERIMENT 6 V2 COMPLETE")

if failed:
    raise SystemExit(1)
