
import sys
import json
import time
import random
import sqlite3
import argparse
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from skill_extractor import SkillExtractor
from hybrid_engine import HybridEngine

DB_PATH = ROOT / "database" / "skillbridge.db"

DATA_PATH = (
    ROOT / "datasets" / "processed" /
    "skillspan" / "test.json"
)

RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit",
    type=int,
    default=200
)

args = parser.parse_args()

if args.limit < 0:
    parser.error("Limit must be non-negative.")


print("=" * 60)
print("EXPERIMENT 1: SKILLSPAN COMPETENCY DETECTION")
print("=" * 60)


# 1. Load the independent test dataset

with DATA_PATH.open(encoding="utf-8") as file:

    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

print("Available test records:", len(records))


# Reproducible random sample for the pilot

random.seed(42)

if args.limit and args.limit < len(records):

    records = random.sample(
        records,
        args.limit
    )

print("Evaluated records:", len(records))


# 2. Prepare ground truth labels

samples = []

for record in records:

    text = " ".join(record["tokens"])

    annotations = (
        record["tags_skill"] +
        record["tags_knowledge"]
    )

    actual = int(
        any(tag != "O" for tag in annotations)
    )

    samples.append({
        "idx": record["idx"],
        "source": record.get("source", ""),
        "text": text,
        "actual": actual
    })


# 3. Initialize AI engines

print("\nInitializing models...")

baseline = SkillExtractor()

hybrid = HybridEngine()

knowledge = hybrid.knowledge

semantic = hybrid.semantic


# 4. Define comparative methods

models = {
    "Keyword Matching":
        lambda text: baseline.keyword_extract(text),

    "TF-IDF":
        lambda text: baseline.similarity_extract(
            text,
            threshold=0.35
        ),

    "Knowledge Matching":
        lambda text: [
            item
            for item in knowledge.extract(text)
            if not item.get("ambiguous")
        ],

    "MiniLM":
        lambda text: semantic.extract(
            text,
            threshold=0.65
        ),

    "SkillBridge Hybrid AI":
        lambda text: hybrid.extract(
            text,
            threshold=0.65
        )["skills"]
}


# 5. Execute experiments

results = []
predictions = []

actual_labels = [
    sample["actual"]
    for sample in samples
]

print(
    "Positive samples:",
    sum(actual_labels)
)

print(
    "Negative samples:",
    len(actual_labels) - sum(actual_labels)
)

experiment_name = (
    f"SkillSpan Sentence Detection "
    f"(n={len(samples)})"
)

for model_name, predict in models.items():

    print("\nEvaluating:", model_name)

    predicted_labels = []

    started = time.perf_counter()

    for index, sample in enumerate(samples):

        extracted = predict(sample["text"])

        predicted = int(len(extracted) > 0)

        predicted_labels.append(predicted)

        predictions.append({
            "model": model_name,
            "record_id": sample["idx"],
            "source": sample["source"],
            "text": sample["text"],
            "actual": sample["actual"],
            "predicted": predicted,
            "candidate_count": len(extracted)
        })

        if (index + 1) % 20 == 0:

            print(
                f"Processed {index + 1}"
                f"/{len(samples)}"
            )

    elapsed = time.perf_counter() - started

    precision = precision_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    f1 = f1_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    tn, fp, fn, tp = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    ).ravel()

    result = {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "precision_score": round(precision, 4),
        "recall_score": round(recall, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "execution_time": round(elapsed, 4),
        "samples": len(samples),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn)
    }

    results.append(result)

    print("\nMODEL RESULTS")
    print("Precision:", result["precision_score"])
    print("Recall:", result["recall_score"])
    print("F1-score:", result["f1_score"])
    print("Accuracy:", result["accuracy"])
    print("Execution time:", elapsed)


# 6. Export results

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "experiment_1_results.csv",
    index=False
)

pd.DataFrame(predictions).to_csv(
    RESULTS_DIR / "experiment_1_predictions.csv",
    index=False
)


# 7. Store results in SQLite

with sqlite3.connect(DB_PATH) as conn:

    conn.execute("""
        DELETE FROM research_results
        WHERE experiment_name = ?
    """, (experiment_name,))

    for result in results:

        conn.execute("""
            INSERT INTO research_results (
                experiment_name,
                model_name,
                precision_score,
                recall_score,
                f1_score,
                accuracy,
                execution_time
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            result["experiment_name"],
            result["model_name"],
            result["precision_score"],
            result["recall_score"],
            result["f1_score"],
            result["accuracy"],
            result["execution_time"]
        ))

    conn.commit()


# 8. Display final comparison

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    results_df[
        [
            "model_name",
            "precision_score",
            "recall_score",
            "f1_score",
            "accuracy",
            "execution_time"
        ]
    ].to_string(index=False)
)

print("\nResults exported successfully.")

print("Research database updated.")

print("EXPERIMENT 1 COMPLETE")
