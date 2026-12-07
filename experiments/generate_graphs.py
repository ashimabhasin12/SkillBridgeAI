
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"

FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300
})

generated = []
skipped = []


def load_csv(filename):

    path = RESULTS / filename

    if not path.exists():

        print("Pending:", filename)

        skipped.append(filename)

        return None

    try:

        df = pd.read_csv(path)

        if df.empty:
            return None

        return df

    except Exception as error:

        print("Unable to read:", filename, error)

        return None


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    generated.append(name)

    print("Generated:", name)


def grouped_chart(
    df, category, metrics,
    title, ylabel, filename,
    upper_limit=None
):

    available = [
        metric for metric in metrics
        if metric in df.columns
    ]

    if category not in df.columns or not available:
        print("Missing chart columns:", filename)
        return

    data = df.set_index(category)[available]

    data = data.apply(
        pd.to_numeric, errors="coerce"
    )

    if data.dropna(how="all").empty:
        return

    ax = data.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.75
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")

    if upper_limit is not None:
        ax.set_ylim(0, upper_limit)

    ax.legend(loc="best")

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    save_figure(
        ax.get_figure(),
        filename
    )


print("=" * 60)
print("SKILLBRIDGE AI — RESEARCH VISUALIZATIONS")
print("=" * 60)


# FIGURE 1: Competency detection performance

df = load_csv("experiment_1_results.csv")

if df is not None:

    grouped_chart(
        df,
        "model_name",
        [
            "precision_score",
            "recall_score",
            "f1_score",
            "precision",
            "recall",
            "f1",
            "accuracy"
        ],
        "SkillSpan Competency Detection Performance",
        "Score",
        "figure_1_skill_detection",
        1.05
    )

    grouped_chart(
        df,
        "model_name",
        ["execution_time"],
        "Competency Detection Execution Time",
        "Time (seconds)",
        "figure_2_detection_runtime"
    )


# FIGURE 3: ESCO competency matching

df = load_csv("experiment_2_results.csv")

if df is not None:

    if "dataset" in df.columns:

        for dataset, subset in df.groupby("dataset"):

            name = Path(str(dataset)).stem

            grouped_chart(
                subset,
                "model_name",
                [
                    "accuracy_at_1",
                    "recall_at_5",
                    "mrr_at_5"
                ],
                f"ESCO Competency Matching: {name}",
                "Score",
                f"figure_3_{name}",
                1.05
            )


# FIGURE 4: Potential curriculum gaps

df = load_csv(
    "experiment_3_priority_gaps.csv"
)

if df is not None:

    required = {
        "skill",
        "industry_demand_percentage"
    }

    if required.issubset(df.columns):

        top = df.nlargest(
            15,
            "industry_demand_percentage"
        ).sort_values(
            "industry_demand_percentage"
        )

        fig, ax = plt.subplots(
            figsize=(10, 7)
        )

        ax.barh(
            top["skill"],
            top["industry_demand_percentage"]
        )

        ax.set_title(
            "High-Demand Potential Curriculum Gaps"
        )

        ax.set_xlabel(
            "Job advertisements mentioning skill (%)"
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

        save_figure(
            fig,
            "figure_4_curriculum_gaps"
        )


# FIGURE 5: Academic occupational alignment

df = load_csv(
    "experiment_3_occupation_alignment.csv"
)

if df is not None:

    grouped_chart(
        df,
        "occupation",
        [
            "overall_coverage",
            "essential_coverage"
        ],
        "Academic Alignment with ESCO Occupations",
        "Estimated coverage (%)",
        "figure_5_occupation_alignment",
        105
    )


# FIGURE 6: Student competency coverage

df = load_csv(
    "experiment_4_role_summary.csv"
)

if df is not None:

    grouped_chart(
        df,
        "target_role",
        [
            "mean_technical_coverage",
            "mean_combined_coverage"
        ],
        "Student Competency Coverage by Career",
        "Estimated coverage (%)",
        "figure_6_student_coverage",
        105
    )


# FIGURE 7: Recommendation evaluation

df = load_csv(
    "experiment_5_results.csv"
)

if df is not None:

    grouped_chart(
        df,
        "scenario",
        [
            "recommendation_coverage",
            "structural_relevance",
            "essential_skill_prioritization"
        ],
        "Recommendation Consistency Across Scenarios",
        "Score",
        "figure_7_recommendation_evaluation",
        1.05
    )


# FIGURE 8: Application functionality

df = load_csv(
    "experiment_6_results.csv"
)

if df is not None:

    if "passed" in df.columns:

        passed = int(
            df["passed"]
            .astype(str)
            .str.lower()
            .eq("true")
            .sum()
        )

        failed = len(df) - passed

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        bars = ax.bar(
            ["Passed", "Failed"],
            [passed, failed]
        )

        ax.bar_label(bars)

        ax.set_title(
            "Application Functionality Test Results"
        )

        ax.set_ylabel("Executed tests")

        save_figure(
            fig,
            "figure_8_system_functionality"
        )


# FIGURE 9: LLM computational performance

df = load_csv(
    "llm_performance_evaluation.csv"
)

if df is not None:

    df["configuration"] = (
        df["model"].astype(str)
        + " | "
        + df["rag_enabled"]
        .astype(str)
        .str.lower()
        .map({
            "true": "RAG",
            "false": "No RAG"
        })
    )

    grouped_chart(
        df,
        "configuration",
        ["mean_response_time"],
        "LLM Response Time Comparison",
        "Time (seconds)",
        "figure_9_llm_latency"
    )

    grouped_chart(
        df,
        "configuration",
        ["mean_tokens_per_second"],
        "LLM Generation Speed",
        "Tokens per second",
        "figure_10_llm_generation_speed"
    )

    grouped_chart(
        df,
        "configuration",
        ["success_rate"],
        "LLM Request Success Rate",
        "Success rate (%)",
        "figure_11_llm_reliability",
        105
    )


# FIGURE 12: Reviewed recommendation quality

df = load_csv(
    "llm_quality_evaluation.csv"
)

if df is not None:

    df["configuration"] = (
        df["model"].astype(str)
        + " | "
        + df["rag_enabled"]
        .astype(str)
        .str.lower()
        .map({
            "true": "RAG",
            "false": "No RAG"
        })
    )

    grouped_chart(
        df,
        "configuration",
        [
            "mean_relevance",
            "mean_factual_accuracy",
            "mean_personalization",
            "mean_actionability"
        ],
        "LLM Recommendation Quality",
        "Human evaluation score (0–4)",
        "figure_12_llm_quality",
        4.2
    )

    grouped_chart(
        df,
        "configuration",
        ["mean_unsupported_claims"],
        "Unsupported Claims Across LLMs",
        "Mean unsupported claims per response",
        "figure_13_unsupported_claims"
    )


# FIGURE 14: Paired effect of RAG

df = load_csv(
    "llm_rag_comparison.csv"
)

if df is not None:

    grouped_chart(
        df,
        "model",
        [
            "baseline_quality",
            "rag_quality"
        ],
        "Effect of RAG on Recommendation Quality",
        "Reviewed quality score (0–100)",
        "figure_14_rag_quality_comparison",
        105
    )


print("\n" + "=" * 60)

print("Figures generated:", len(generated))

print("Pending result files:", len(skipped))

print("Output folder:", FIGURES)

print("\nVISUALIZATION PROCESS COMPLETE")
