
import pandas as pd
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

experiments = {
    "Experiment 1 - Competency Detection":
        "experiment_1_results.csv",
    "Experiment 2 - ESCO Matching":
        "experiment_2_results.csv",
    "Experiment 3 - Curriculum Alignment":
        "experiment_3_summary.csv",
    "Experiment 4 - Student Coverage":
        "experiment_4_summary.csv",
    "Experiment 5 - Recommendations":
        "experiment_5_summary.csv",
    "Experiment 6 - System Performance":
        "experiment_6_summary.csv",
    "Experiments 7-8 - LLM Comparison":
        "llm_experiment_results.csv",
    "Experiments 9-10 - LLM Quality":
        "llm_quality_evaluation.csv"
}

records = []

print("=" * 65)
print("SKILLBRIDGE AI - RESEARCH STATUS")
print("=" * 65)

# Check experiment results

for experiment, filename in experiments.items():

    path = RESULTS / filename
    status = "PENDING"
    rows = 0
    df = None

    if path.exists():
        try:
            df = pd.read_csv(path)
            rows = len(df)
            status = "RESULTS AVAILABLE" if rows > 0 else "EMPTY"

        except Exception as error:
            status = f"ERROR: {error}"

    records.append({
        "experiment": experiment,
        "result_file": filename,
        "status": status,
        "records": rows
    })

    print("\n" + "-" * 65)
    print(experiment)
    print("Status:", status)
    print("Records:", rows)

    if df is not None and rows > 0:
        display_df = df.drop(
            columns=["response", "text", "error"],
            errors="ignore"
        )

        print(display_df.head(10).to_string(index=False))

# Check LLM experiment progress

llm_path = RESULTS / "llm_experiment_responses.jsonl"

print("\n" + "=" * 65)
print("LLM EXPERIMENT PROGRESS")
print("=" * 65)

if llm_path.exists():

    responses = {}

    with llm_path.open("r", encoding="utf-8") as file:

        for line in file:

            try:
                row = json.loads(line)

                key = (
                    row["scenario_id"],
                    row["model"],
                    row["rag_enabled"]
                )

                responses[key] = row

            except (ValueError, KeyError):
                continue

    successful = sum(
        bool(row.get("success"))
        and bool(str(row.get("response") or "").strip())
        for row in responses.values()
    )

    failed = len(responses) - successful
    planned = 60
    progress = successful / planned * 100

    print("Attempted configurations:", len(responses))
    print("Successful configurations:", successful)
    print("Unsuccessful configurations:", failed)
    print("Planned configurations:", planned)
    print(f"Progress: {progress:.2f}%")

else:
    print("No LLM responses saved yet.")

# Check research graphs

figures = RESULTS / "figures"

png_files = list(figures.glob("*.png"))
pdf_files = list(figures.glob("*.pdf"))

print("\n" + "=" * 65)
print("RESEARCH VISUALIZATIONS")
print("=" * 65)

print("PNG graphs:", len(png_files))
print("PDF graphs:", len(pdf_files))

for file in sorted(png_files):
    print("-", file.name)

# Export research status

summary = pd.DataFrame(records)

summary.to_csv(
    RESULTS / "research_status.csv",
    index=False
)

# Overall research progress

available = sum(
    row["status"] == "RESULTS AVAILABLE"
    for row in records
)

total = len(records)
pending = total - available
availability = available / total * 100

print("\n" + "=" * 65)
print("OVERALL RESEARCH STATUS")
print("=" * 65)

print("Result groups available:", available)
print("Total result groups:", total)
print("Pending result groups:", pending)
print(f"Result availability: {availability:.2f}%")
print("Status report saved:", RESULTS / "research_status.csv")

print("VERIFICATION COMPLETE")
