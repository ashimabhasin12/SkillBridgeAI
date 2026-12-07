
import sys
import time
import sqlite3
import argparse
import unicodedata
import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from semantic_engine import SemanticEngine

DB_PATH = ROOT / "database" / "skillbridge.db"

DATA = ROOT / "datasets" / "processed" / "esco_benchmark"

RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit", type=int, default=0
)

args = parser.parse_args()


def normalize(text):

    return unicodedata.normalize(
        "NFKC", str(text)
    ).casefold().strip()


print("=" * 60)
print("EXPERIMENT 2: ESCO COMPETENCY MATCHING")
print("=" * 60)


# 1. Initialize semantic engine

engine = SemanticEngine()

labels = engine.skills["preferredLabel"].tolist()

uris = engine.skills["conceptUri"].tolist()

uri_index = {
    uri: index
    for index, uri in enumerate(uris)
}


# 2. Load ESCO preferred and alternative labels

with sqlite3.connect(DB_PATH) as conn:

    vocabulary = pd.read_sql_query("""
        SELECT conceptUri,
               preferredLabel,
               altLabels
        FROM esco_skills
    """, conn).fillna("")


preferred = defaultdict(set)

aliases = defaultdict(set)

documents = labels.copy()

for row in vocabulary.itertuples():

    if row.conceptUri not in uri_index:
        continue

    index = uri_index[row.conceptUri]

    preferred[
        normalize(row.preferredLabel)
    ].add(index)

    aliases[
        normalize(row.preferredLabel)
    ].add(index)

    for alias in row.altLabels.splitlines():

        if alias.strip():
            aliases[normalize(alias)].add(index)

    documents[index] = (
        row.preferredLabel + " " + row.altLabels
    )


# 3. Build TF-IDF baseline

print("Building TF-IDF vocabulary...")

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True,
    token_pattern=r"(?u)\b\w[\w+#.-]*"
)

tfidf_vectors = vectorizer.fit_transform(
    documents
)


# 4. Ranking helper

def top_five(scores, minimum):

    indices = np.argsort(
        -scores, kind="stable"
    )[:5]

    return [
        int(index)
        for index in indices
        if scores[index] > minimum
    ]


# 5. Load benchmark test files

files = sorted(
    DATA.glob("*test_annotations.csv")
)

if not files:
    raise FileNotFoundError(
        "ESCO benchmark test files not found."
    )

all_results = []
all_predictions = []
dataset_summary = []


# 6. Evaluate each benchmark subset separately

for file in files:

    print("\nDATASET:", file.name)

    df = pd.read_csv(file).fillna("")

    required_columns = {
        "sentence", "span", "sub_span", "label"
    }

    if not required_columns.issubset(df.columns):

        print("Unexpected dataset columns.")
        continue

    df["record_id"] = df.index

    absent = df["label"].map(normalize).isin([
        "", "label not present"
    ])

    absent_count = int(absent.sum())

    eligible = df.loc[~absent].copy()

    eligible["phrase"] = eligible.apply(
        lambda row: (
            str(row["sub_span"]).strip()
            or str(row["span"]).strip()
        ),
        axis=1
    )

    eligible["gold_indices"] = eligible[
        "label"
    ].map(
        lambda label: sorted(
            preferred.get(normalize(label), set())
        )
    )

    unresolved = eligible[
        eligible["gold_indices"].map(len) == 0
    ]

    samples = eligible[
        eligible["gold_indices"].map(len) > 0
    ].copy()

    empty_phrases = int(
        samples["phrase"].eq("").sum()
    )

    samples = samples[
        samples["phrase"].ne("")
    ]

    if args.limit > 0:
        samples = samples.sample(
            n=min(args.limit, len(samples)),
            random_state=42
        )

    samples = samples.reset_index(drop=True)

    dataset_summary.append({
        "dataset": file.name,
        "original_records": len(df),
        "label_not_present": absent_count,
        "unresolved_labels": len(unresolved),
        "empty_phrases": empty_phrases,
        "evaluated_records": len(samples)
    })

    print("Original records:", len(df))
    print("Label not present:", absent_count)
    print("Unresolved labels:", len(unresolved))
    print("Evaluated records:", len(samples))

    if samples.empty:
        continue

    phrases = samples["phrase"].tolist()

    gold = samples["gold_indices"].tolist()

    rankings = {}
    runtimes = {}


    # Model A: Exact preferred labels

    started = time.perf_counter()

    rankings["Keyword Matching"] = [
        sorted(
            preferred.get(normalize(phrase), set())
        )[:5]
        for phrase in phrases
    ]

    runtimes["Keyword Matching"] = (
        time.perf_counter() - started
    )


    # Model B: TF-IDF retrieval

    started = time.perf_counter()

    lexical_queries = vectorizer.transform(
        phrases
    )

    lexical_predictions = []

    for start in range(0, len(phrases), 64):

        scores = (
            lexical_queries[start:start + 64]
            @ tfidf_vectors.T
        ).toarray()

        for row in scores:

            lexical_predictions.append(
                top_five(row, 0)
            )

    rankings["TF-IDF"] = lexical_predictions

    runtimes["TF-IDF"] = (
        time.perf_counter() - started
    )


    # Model C: Knowledge-based alias retrieval

    started = time.perf_counter()

    rankings["Knowledge Matching"] = [
        sorted(
            aliases.get(normalize(phrase), set())
        )[:5]
        for phrase in phrases
    ]

    runtimes["Knowledge Matching"] = (
        time.perf_counter() - started
    )


    # Model D: MiniLM semantic retrieval

    print("\nGenerating batch embeddings...")

    started = time.perf_counter()

    query_embeddings = engine.model.encode(
        phrases,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    semantic_predictions = []

    for start in range(0, len(phrases), 64):

        scores = (
            query_embeddings[start:start + 64]
            @ engine.embeddings.T
        )

        for row in scores:

            semantic_predictions.append(
                top_five(row, 0)
            )

    rankings["MiniLM"] = semantic_predictions

    runtimes["MiniLM"] = (
        time.perf_counter() - started
    )


    # Model E: Hybrid retrieval
    # Combine exact alias evidence and semantic similarity

    started = time.perf_counter()

    hybrid_predictions = []

    for start in range(0, len(phrases), 64):

        scores = (
            query_embeddings[start:start + 64]
            @ engine.embeddings.T
        )

        for offset, row in enumerate(scores):

            index = start + offset

            combined = row.copy()

            matches = aliases.get(
                normalize(phrases[index]),
                set()
            )

            for match in matches:

                combined[match] += 1.0

            hybrid_predictions.append(
                top_five(combined, 0)
            )

    rankings["SkillBridge Hybrid AI"] = (
        hybrid_predictions
    )

    # Include semantic processing for hybrid runtime

    runtimes["SkillBridge Hybrid AI"] = (
        runtimes["MiniLM"]
        + time.perf_counter() - started
    )


    # 7. Calculate ranking metrics

    for model_name, predictions in rankings.items():

        top1_hits = []
        top5_hits = []
        reciprocal_ranks = []

        for index, prediction in enumerate(predictions):

            expected = set(gold[index])

            hit1 = int(
                bool(prediction)
                and prediction[0] in expected
            )

            hit5 = int(
                bool(expected.intersection(prediction))
            )

            rank = next(
                (
                    position
                    for position, candidate in enumerate(
                        prediction, start=1
                    )
                    if candidate in expected
                ),
                None
            )

            reciprocal_rank = (
                1 / rank if rank else 0
            )

            top1_hits.append(hit1)
            top5_hits.append(hit5)

            reciprocal_ranks.append(
                reciprocal_rank
            )

            all_predictions.append({
                "dataset": file.name,
                "model": model_name,
                "record_id": samples.iloc[index]["record_id"],
                "phrase": phrases[index],
                "expected_label":
                    samples.iloc[index]["label"],
                "predicted_label":
                    labels[prediction[0]]
                    if prediction else "",
                "top5_labels": " | ".join(
                    labels[item]
                    for item in prediction
                ),
                "correct_at_1": hit1,
                "correct_at_5": hit5,
                "reciprocal_rank_at_5":
                    reciprocal_rank
            })

        result = {
            "experiment_name":
                "ESCO Linking - " + file.stem
                + f" (n={len(samples)})",
            "dataset": file.name,
            "model_name": model_name,
            "samples": len(samples),
            "accuracy_at_1": float(
                np.mean(top1_hits)
            ),
            "recall_at_5": float(
                np.mean(top5_hits)
            ),
            "mrr_at_5": float(
                np.mean(reciprocal_ranks)
            ),
            "execution_time": runtimes[model_name]
        }

        all_results.append(result)

        print("\nMODEL:", model_name)

        print(
            "Accuracy@1:",
            round(result["accuracy_at_1"], 4)
        )

        print(
            "Recall@5:",
            round(result["recall_at_5"], 4)
        )

        print(
            "MRR@5:",
            round(result["mrr_at_5"], 4)
        )


# 8. Export experiment results

results_df = pd.DataFrame(all_results)

if results_df.empty:

    raise RuntimeError(
        "No benchmark records were evaluated."
    )

results_df.to_csv(
    RESULTS / "experiment_2_results.csv",
    index=False
)

pd.DataFrame(all_predictions).to_csv(
    RESULTS / "experiment_2_predictions.csv",
    index=False
)

pd.DataFrame(dataset_summary).to_csv(
    RESULTS / "experiment_2_dataset_summary.csv",
    index=False
)


# 9. Update research database

with sqlite3.connect(DB_PATH) as conn:

    for name in results_df[
        "experiment_name"
    ].unique():

        conn.execute("""
            DELETE FROM research_results
            WHERE experiment_name = ?
        """, (name,))

    for result in all_results:

        conn.execute("""
            INSERT INTO research_results (
                experiment_name,
                model_name,
                accuracy,
                execution_time
            )
            VALUES (?, ?, ?, ?)
        """, (
            result["experiment_name"],
            result["model_name"],
            result["accuracy_at_1"],
            result["execution_time"]
        ))

    conn.commit()


print("\nFINAL EXPERIMENT 2 RESULTS")

print(results_df.to_string(index=False))

print("\nEXPERIMENT 2 COMPLETE")
