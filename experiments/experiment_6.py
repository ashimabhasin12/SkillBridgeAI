
import time
import json
import uuid
import statistics
import urllib.request
import urllib.error
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

BASE_URL = "http://127.0.0.1:8000"

results = []
token = None


def request(path, method="GET", payload=None,
            authenticated=True, expected=200,
            raw=None, content_type=None):

    headers = {}

    if authenticated and token:
        headers["Authorization"] = "Bearer " + token

    body = raw

    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    if content_type:
        headers["Content-Type"] = content_type

    req = urllib.request.Request(
        BASE_URL + path,
        data=body,
        headers=headers,
        method=method
    )

    started = time.perf_counter()

    try:

        with urllib.request.urlopen(
            req, timeout=300
        ) as response:

            status = response.status
            content = response.read()

    except urllib.error.HTTPError as error:

        status = error.code
        content = error.read()

    elapsed = time.perf_counter() - started

    try:
        data = json.loads(content)
    except Exception:
        data = {}

    return status, data, elapsed


def test(name, path, method="GET",
         payload=None, authenticated=True,
         expected=200, validator=None,
         raw=None, content_type=None):

    try:

        status, data, elapsed = request(
            path,
            method,
            payload,
            authenticated,
            expected,
            raw,
            content_type
        )

        passed = status == expected

        if passed and validator:
            passed = bool(validator(data))

        result = {
            "test": name,
            "endpoint": path,
            "expected_status": expected,
            "actual_status": status,
            "passed": passed,
            "response_time_seconds": round(elapsed, 4)
        }

    except Exception as error:

        data = {}

        result = {
            "test": name,
            "endpoint": path,
            "expected_status": expected,
            "actual_status": None,
            "passed": False,
            "error": str(error),
            "response_time_seconds": None
        }

    results.append(result)

    print(
        name,
        "|",
        "PASS" if result["passed"] else "FAIL",
        "|",
        result["response_time_seconds"],
        "seconds"
    )

    return data


print("=" * 60)
print("EXPERIMENT 6: SYSTEM FUNCTIONALITY AND PERFORMANCE")
print("=" * 60)


# 1. Backend and database

test(
    "Backend health",
    "/api/health",
    validator=lambda d: d.get("backend") == "Connected"
)

test(
    "Dataset statistics",
    "/api/statistics",
    validator=lambda d: d.get("esco_skills", 0) > 0
)


# 2. Registration and authentication

email = f"experiment_{uuid.uuid4().hex[:10]}@example.com"
password = "SkillBridgeTest2026!"

test(
    "User registration",
    "/api/auth/register",
    method="POST",
    payload={
        "full_name": "Experiment Test User",
        "email": email,
        "password": password
    },
    expected=201
)

login = test(
    "User login",
    "/api/auth/login",
    method="POST",
    payload={
        "email": email,
        "password": password
    },
    validator=lambda d: bool(d.get("access_token"))
)

token = login.get("access_token")

if not token:
    raise RuntimeError("Authentication failed.")

test(
    "Authenticated profile",
    "/api/auth/me",
    validator=lambda d: d.get("email") == email
)

test(
    "Unauthorized access rejection",
    "/api/auth/me",
    authenticated=False,
    expected=401
)


# 3. Resume extraction

boundary = "SkillBridgeTestBoundary"

resume = (
    "Computing Science student with Python, "
    "JavaScript, HTML, CSS, SQL and Git."
)

body = (
    f"--{boundary}\r\n"
    'Content-Disposition: form-data; '
    'name="file"; filename="test_resume.txt"\r\n'
    "Content-Type: text/plain\r\n\r\n"
    f"{resume}\r\n"
    f"--{boundary}--\r\n"
).encode("utf-8")

test(
    "Resume upload and extraction",
    "/api/upload-resume",
    method="POST",
    raw=body,
    content_type=f"multipart/form-data; boundary={boundary}",
    validator=lambda d: "Python" in d.get("extracted_text", "")
)


# 4. Academic and career information

test(
    "University course retrieval",
    "/api/courses",
    validator=lambda d: isinstance(d, list) and len(d) > 0
)

occupations = test(
    "Occupation search",
    "/api/occupations?query=web%20developer",
    validator=lambda d: isinstance(d, list) and len(d) > 0
)

occupation_uri = None

if occupations:

    exact = [
        item for item in occupations
        if item["preferredLabel"].casefold()
        == "web developer"
    ]

    occupation_uri = (
        exact[0] if exact else occupations[0]
    )["conceptUri"]


# 5. AI analysis

analysis = {}

if occupation_uri:

    analysis = test(
        "Hybrid AI skill gap analysis",
        "/api/hybrid/analyze",
        method="POST",
        payload={
            "resume_text": resume,
            "occupation_uri": occupation_uri,
            "course_codes": [
                "COMP 2680",
                "COMP 3520",
                "COMP 3610"
            ],
            "weekly_hours": 10,
            "method": "hybrid"
        },
        validator=lambda d: (
            "report" in d
            and "recommendations" in d
            and "roadmap" in d
        )
    )


# 6. Persistent report storage

if "report" in analysis:

    saved = test(
        "Save skill gap report",
        "/api/reports/save",
        method="POST",
        payload=analysis
    )

    test(
        "Retrieve report history",
        "/api/reports/history",
        validator=lambda d: (
            isinstance(d, list) and len(d) > 0
        )
    )

    report_id = saved.get("report_id")

    if report_id:

        test(
            "Retrieve saved report",
            f"/api/reports/{report_id}",
            validator=lambda d: "report" in d
        )

        test(
            "Delete saved report",
            f"/api/reports/{report_id}",
            method="DELETE"
        )


# 7. University and industry portals

test(
    "University analytics",
    "/api/university/overview",
    validator=lambda d: d.get("total_courses", 0) > 0
)

test(
    "Employer analytics",
    "/api/employer/overview",
    validator=lambda d: d.get(
        "total_job_advertisements", 0
    ) > 0
)

test(
    "Industry skill demand",
    "/api/employer/skill-demand",
    validator=lambda d: len(d.get("skills", [])) > 0
)


# 8. Competency assessments

test(
    "Assessment categories",
    "/api/assessments/skills",
    validator=lambda d: len(d) > 0
)

test(
    "Assessment question retrieval",
    "/api/assessments/quiz?skill=Python",
    validator=lambda d: len(d.get("questions", [])) == 5
)

test(
    "Automatic assessment grading",
    "/api/assessments/submit",
    method="POST",
    payload={
        "skill": "Python",
        "answers": [1, 1, 2, 3, 0]
    },
    validator=lambda d: d.get("score") == 100
)

test(
    "Assessment history",
    "/api/assessments/history",
    validator=lambda d: len(d) > 0
)


# 9. Research dashboard

test(
    "Research overview",
    "/api/research/overview",
    validator=lambda d: "statistics" in d
)

test(
    "Research results",
    "/api/research/results",
    validator=lambda d: isinstance(d, list)
)


# 10. Repeated API performance measurements

for i in range(10):

    test(
        f"Statistics performance trial {i + 1}",
        "/api/statistics"
    )


# 11. Save experimental results

df = pd.DataFrame(results)

df.to_csv(
    RESULTS / "experiment_6_results.csv",
    index=False
)

passed = int(df["passed"].sum())

times = [
    item["response_time_seconds"]
    for item in results
    if item["response_time_seconds"] is not None
]

summary = {
    "total_tests": len(df),
    "passed_tests": passed,
    "failed_tests": len(df) - passed,
    "test_pass_rate": passed / len(df),
    "mean_response_time_seconds":
        statistics.mean(times) if times else None,
    "median_response_time_seconds":
        statistics.median(times) if times else None,
    "maximum_response_time_seconds":
        max(times) if times else None
}

pd.DataFrame([summary]).to_csv(
    RESULTS / "experiment_6_summary.csv",
    index=False
)

print("\nFINAL SYSTEM EVALUATION")
print("=" * 60)

for key, value in summary.items():
    print(key, ":", value)

print("\nEXPERIMENT 6 COMPLETE")
