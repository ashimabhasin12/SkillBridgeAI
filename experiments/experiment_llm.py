
import sys
import json
import time
import argparse
import csv
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from rag_engine import RAGEngine

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit", type=int, default=10
)

args = parser.parse_args()

engine = RAGEngine()

MODELS = ["qwen", "llama", "gemma"]

scenarios = [

    {
        "id": 1,
        "name": "Beginner Web Developer",
        "career": "web developer",
        "profile": "HTML, CSS and basic JavaScript.",
        "courses": ["COMP 2680"]
    },

    {
        "id": 2,
        "name": "Intermediate Web Developer",
        "career": "web developer",
        "profile": "HTML, CSS, JavaScript, SQL and Git.",
        "courses": ["COMP 2680", "COMP 4621"]
    },

    {
        "id": 3,
        "name": "Software Developer",
        "career": "software developer",
        "profile": "Python, Java and algorithms.",
        "courses": ["COMP 2230", "COMP 3520"]
    },

    {
        "id": 4,
        "name": "Database Administrator",
        "career": "database administrator",
        "profile": "SQL, MySQL and database design.",
        "courses": ["COMP 3610"]
    },

    {
        "id": 5,
        "name": "Data Analyst",
        "career": "data analyst",
        "profile": "Python, spreadsheets and basic SQL.",
        "courses": ["COMP 2230"]
    },

    {
        "id": 6,
        "name": "Software Tester",
        "career": "software tester",
        "profile": "Java, manual testing and Git.",
        "courses": ["COMP 3520"]
    },

    {
        "id": 7,
        "name": "Cybersecurity Career",
        "career": "ICT security specialist",
        "profile": "Networking, Linux and Python.",
        "courses": ["COMP 3260"]
    },

    {
        "id": 8,
        "name": "Student Without Experience",
        "career": "web developer",
        "profile": "",
        "courses": ["COMP 2680", "COMP 3520"]
    },

    {
        "id": 9,
        "name": "Self-Taught Developer",
        "career": "software developer",
        "profile": "Python, JavaScript and personal projects.",
        "courses": []
    },

    {
        "id": 10,
        "name": "Advanced Computing Student",
        "career": "software developer",
        "profile": (
            "Python, Java, SQL, Git, algorithms, "
            "software engineering and web development."
        ),
        "courses": [
            "COMP 2230",
            "COMP 3520",
            "COMP 3610",
            "COMP 4621"
        ]
    }

]

scenarios = scenarios[:args.limit]

QUESTION = (
    "Identify three priority competencies I should "
    "develop for my target career. Explain why each "
    "is relevant and suggest one practical learning "
    "activity for each competency. Do not assume "
    "that course completion proves proficiency. "
    "Clearly distinguish evidence from uncertainty."
)

OUTPUT = RESULTS / "llm_experiment_responses.jsonl"

print("=" * 60)
print("SKILLBRIDGE AI: LLM COMPARISON")
print("=" * 60)

print("Models:", MODELS)
print("Scenarios:", len(scenarios))
print("Total configurations:", len(scenarios) * 6)


# Resume interrupted experiments

records = {}

if OUTPUT.exists():

    with OUTPUT.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:

            try:

                record = json.loads(line)

                key = (
                    record["scenario_id"],
                    record["model"],
                    record["rag_enabled"]
                )

                records[key] = record

            except json.JSONDecodeError:

                print("Skipping incomplete record.")


# Generate responses

for model in MODELS:

    for scenario in scenarios:

        for use_rag in [False, True]:

            key = (
                scenario["id"],
                model,
                use_rag
            )

            if (
                key in records
                and records[key].get("success")
                and records[key].get("response", "").strip()
            ):

                print("Already completed:", key)

                continue

            print("\n" + "-" * 50)

            print("Model:", model)
            print("Scenario:", scenario["name"])
            print("RAG:", use_rag)

            try:

                response = engine.answer(

                    question=QUESTION,

                    career=scenario["career"],

                    student_profile=scenario["profile"],

                    course_codes=scenario["courses"],

                    model=model,

                    use_rag=use_rag

                )

            except Exception as error:

                response = {
                    "success": False,
                    "response": "",
                    "error": str(error)
                }

            record = {

                **response,

                "scenario_id": scenario["id"],

                "scenario_name": scenario["name"],

                "career": scenario["career"],

                "student_profile": scenario["profile"],

                "course_codes": scenario["courses"],

                "question": QUESTION,

                "model": model,

                "rag_enabled": use_rag

            }

            if not record.get("response", "").strip():

                record["success"] = False

            records[key] = record

            # Save immediately after each request

            with OUTPUT.open(
                "a", encoding="utf-8"
            ) as file:

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

            print(
                "Success:",
                record.get("success")
            )

            print(
                "Time:",
                record.get("total_execution_time")
            )

            print(
                "Output tokens:",
                record.get("output_tokens")
            )

            print(
                "Completed successfully:",
                sum(
                    bool(r.get("success"))
                    for r in records.values()
                )
            )


# Prepare results for analysis

selected_ids = {
    scenario["id"]
    for scenario in scenarios
}

selected_records = [
    record
    for record in records.values()
    if record["scenario_id"] in selected_ids
]

rows = []

for record in selected_records:

    rows.append({

        "scenario_id":
            record["scenario_id"],

        "scenario_name":
            record["scenario_name"],

        "model":
            record["model"],

        "model_name":
            record.get("model_name"),

        "rag_enabled":
            record["rag_enabled"],

        "success":
            record.get("success", False),

        "execution_time":
            record.get("execution_time"),

        "total_execution_time":
            record.get("total_execution_time"),

        "input_tokens":
            record.get("input_tokens"),

        "output_tokens":
            record.get("output_tokens"),

        "tokens_per_second":
            record.get("tokens_per_second"),

        "done_reason":
            record.get("done_reason"),

        "response":
            record.get("response", ""),

        "error":
            record.get("error", "")

    })

df = pd.DataFrame(rows)

df.to_csv(
    RESULTS / "llm_experiment_results.csv",
    index=False
)

successful = df[df["success"] == True]

if not successful.empty:

    summary = successful.groupby(
        ["model", "rag_enabled"]
    ).agg(

        successful_responses=(
            "success", "count"
        ),

        mean_execution_time=(
            "total_execution_time", "mean"
        ),

        mean_output_tokens=(
            "output_tokens", "mean"
        ),

        mean_tokens_per_second=(
            "tokens_per_second", "mean"
        )

    ).reset_index()

    summary.to_csv(

        RESULTS / "llm_experiment_summary.csv",

        index=False

    )

    print("\nPERFORMANCE SUMMARY")

    print(summary.to_string(index=False))


# Generate blinded manual evaluation sheet

review_path = RESULTS / "llm_manual_evaluation.csv"

key_path = RESULTS / "llm_evaluation_key.csv"

review_rows = []
key_rows = []

shuffled = successful.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

for index, row in shuffled.iterrows():

    review_id = f"R{index + 1:03d}"

    record = records[(
        row["scenario_id"],
        row["model"],
        row["rag_enabled"]
    )]

    review_rows.append({

        "review_id": review_id,

        "scenario_id":
            row["scenario_id"],

        "career":
            record["career"],

        "student_profile":
            record["student_profile"],

        "course_codes":
            ", ".join(record["course_codes"]),

        "response":
            row["response"],

        "relevance_0_to_4": "",

        "factual_accuracy_0_to_4": "",

        "personalization_0_to_4": "",

        "actionability_0_to_4": "",

        "unsupported_claims_count": "",

        "reviewer_notes": ""

    })

    key_rows.append({

        "review_id": review_id,

        "model": row["model"],

        "rag_enabled": row["rag_enabled"]

    })

if not review_path.exists():

    pd.DataFrame(review_rows).to_csv(
        review_path,
        index=False
    )

    pd.DataFrame(key_rows).to_csv(
        key_path,
        index=False
    )

else:

    print(
        "Existing manual evaluation sheet preserved."
    )

print("\nSuccessful responses:", len(successful))

print("Failed responses:", len(df) - len(successful))

print("LLM EXPERIMENT EXECUTION COMPLETE")
