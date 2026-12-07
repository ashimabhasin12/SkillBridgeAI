
import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

print("=" * 60)
print("SKILLBRIDGE AI — LLM EVALUATION")
print("=" * 60)

response_path = (
    RESULTS / "llm_experiment_results.csv"
)

review_path = (
    RESULTS / "llm_manual_evaluation.csv"
)

key_path = (
    RESULTS / "llm_evaluation_key.csv"
)

if not response_path.exists():

    raise FileNotFoundError(
        "Complete the LLM generation experiment first."
    )


# 1. Load generated responses

responses = pd.read_csv(response_path)

responses["success"] = (
    responses["success"]
    .astype(str)
    .str.lower()
    .eq("true")
)

responses["rag_enabled"] = (
    responses["rag_enabled"]
    .astype(str)
    .str.lower()
    .eq("true")
)

responses["successful_time"] = (
    responses["total_execution_time"]
    .where(responses["success"])
)

responses["successful_speed"] = (
    responses["tokens_per_second"]
    .where(responses["success"])
)

responses["truncated"] = (
    responses["done_reason"].eq("length")
    & responses["success"]
)


# 2. Computational performance

performance = responses.groupby(
    ["model", "rag_enabled"]
).agg(

    total_requests=(
        "success", "count"
    ),

    successful_requests=(
        "success", "sum"
    ),

    mean_response_time=(
        "successful_time", "mean"
    ),

    median_response_time=(
        "successful_time", "median"
    ),

    mean_tokens_per_second=(
        "successful_speed", "mean"
    ),

    truncated_responses=(
        "truncated", "sum"
    )

).reset_index()

performance["success_rate"] = (
    performance["successful_requests"]
    / performance["total_requests"]
    * 100
)

performance.to_csv(
    RESULTS / "llm_performance_evaluation.csv",
    index=False
)

print("\nCOMPUTATIONAL PERFORMANCE")

print(
    performance.round(4).to_string(index=False)
)


# 3. Load manually reviewed quality scores

if not review_path.exists() or not key_path.exists():

    print("\nManual evaluation files unavailable.")
    print("Computational results exported.")
    sys_exit = True

else:

    sys_exit = False


if sys_exit:

    raise SystemExit(0)


reviews = pd.read_csv(review_path)

keys = pd.read_csv(key_path)

if (
    reviews["review_id"].duplicated().any()
    or keys["review_id"].duplicated().any()
):

    raise ValueError("Duplicate review identifiers.")


scores = reviews.merge(
    keys,
    on="review_id",
    how="inner",
    validate="one_to_one"
)

scores["rag_enabled"] = (
    scores["rag_enabled"]
    .astype(str)
    .str.lower()
    .eq("true")
)


# 4. Validate review scores

metrics = [

    "relevance_0_to_4",

    "factual_accuracy_0_to_4",

    "personalization_0_to_4",

    "actionability_0_to_4"

]

for metric in metrics:

    scores[metric] = pd.to_numeric(
        scores[metric],
        errors="coerce"
    )

    scores.loc[
        ~scores[metric].between(0, 4),
        metric
    ] = np.nan


scores["unsupported_claims_count"] = (
    pd.to_numeric(
        scores["unsupported_claims_count"],
        errors="coerce"
    )
)

scores.loc[
    scores["unsupported_claims_count"] < 0,
    "unsupported_claims_count"
] = np.nan


reviewed = scores.dropna(
    subset=metrics + ["unsupported_claims_count"]
).copy()

print("\nTotal review records:", len(scores))

print("Fully reviewed responses:", len(reviewed))

print(
    "Pending reviews:",
    len(scores) - len(reviewed)
)


if reviewed.empty:

    print("\nQuality evaluation is pending.")
    print("No quality scores have been fabricated.")

    raise SystemExit(0)


# 5. Overall recommendation quality

reviewed["quality_score_0_to_100"] = (

    reviewed[metrics].mean(axis=1)

    / 4 * 100

)


quality = reviewed.groupby(
    ["model", "rag_enabled"]
).agg(

    evaluated_responses=(
        "review_id", "count"
    ),

    mean_relevance=(
        "relevance_0_to_4", "mean"
    ),

    mean_factual_accuracy=(
        "factual_accuracy_0_to_4", "mean"
    ),

    mean_personalization=(
        "personalization_0_to_4", "mean"
    ),

    mean_actionability=(
        "actionability_0_to_4", "mean"
    ),

    mean_unsupported_claims=(
        "unsupported_claims_count", "mean"
    ),

    overall_quality_score=(
        "quality_score_0_to_100", "mean"
    )

).reset_index()


quality.to_csv(

    RESULTS / "llm_quality_evaluation.csv",

    index=False

)

print("\nQUALITY EVALUATION")

print(quality.round(4).to_string(index=False))


# 6. Paired RAG comparison

without_rag = reviewed[
    reviewed["rag_enabled"] == False
]

with_rag = reviewed[
    reviewed["rag_enabled"] == True
]

paired = without_rag.merge(

    with_rag,

    on=["model", "scenario_id"],

    suffixes=("_baseline", "_rag"),

    validate="one_to_one"

)

if not paired.empty:

    paired["quality_difference"] = (

        paired["quality_score_0_to_100_rag"]

        - paired["quality_score_0_to_100_baseline"]

    )

    paired["unsupported_claims_reduction"] = (

        paired["unsupported_claims_count_baseline"]

        - paired["unsupported_claims_count_rag"]

    )

    comparison = paired.groupby(
        "model"
    ).agg(

        paired_scenarios=(
            "scenario_id", "count"
        ),

        baseline_quality=(
            "quality_score_0_to_100_baseline",
            "mean"
        ),

        rag_quality=(
            "quality_score_0_to_100_rag",
            "mean"
        ),

        mean_quality_difference=(
            "quality_difference", "mean"
        ),

        mean_unsupported_claims_reduction=(
            "unsupported_claims_reduction", "mean"
        )

    ).reset_index()

    comparison.to_csv(

        RESULTS / "llm_rag_comparison.csv",

        index=False

    )

    print("\nPAIRED RAG COMPARISON")

    print(
        comparison.round(4).to_string(index=False)
    )

else:

    print("\nNo complete paired reviews available.")


# 7. Combined research results

combined = performance.merge(

    quality,

    on=["model", "rag_enabled"],

    how="left"

)

combined.to_csv(

    RESULTS / "llm_final_evaluation.csv",

    index=False

)

print("\nFINAL EVALUATION")

print(
    combined.round(4).to_string(index=False)
)

print("\nLLM EVALUATION COMPLETE")
