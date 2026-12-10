
import sys
import time
import sqlite3
import unicodedata
import re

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

RESULTS = ROOT / "results" / "version_2"

RESULTS.mkdir(parents=True, exist_ok=True)


def normalize(text):

    text = unicodedata.normalize(
        "NFKC", str(text)
    ).casefold()

    return re.sub(r"\s+", " ", text).strip()


print("=" * 65)
print("EXPERIMENT 2 V2 - COMPETENCY LINKING")
print("=" * 65)

started = time.perf_counter()

engine = SemanticEngine()

labels = engine.skills["preferredLabel"].tolist()

uris = engine.skills["conceptUri"].tolist()

uri_index = {
    uri: i for i, uri in enumerate(uris)
}

preferred = defaultdict(set)
aliases = defaultdict(set)

documents = labels.copy()

with sqlite3.connect(DB_PATH) as conn:

    vocabulary = pd.read_sql_query("""
        SELECT conceptUri,
               preferredLabel,
               altLabels
        FROM esco_skills
    """, conn).fillna("")


for row in vocabulary.itertuples():

    if row.conceptUri not in uri_index:
        continue

    index = uri_index[row.conceptUri]

    preferred[
        normalize(row.preferredLabel)
    ].add(index)

    names = [row.preferredLabel]

    names.extend(
        row.altLabels.splitlines()
    )

    for name in names:

        if name.strip():

            aliases[
                normalize(name)
            ].add(index)

    documents[index] = " ".join(names)


print("\nBuilding word-level vocabulary...")

word_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True,
    token_pattern=r"(?u)\b\w[\w+#.-]*",
    dtype=np.float32
)

word_vectors = word_vectorizer.fit_transform(
    documents
)

print("Building character-level vocabulary...")

char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(2, 5),
    sublinear_tf=True,
    dtype=np.float32
)

char_vectors = char_vectorizer.fit_transform(
    documents
)


def top_indices(scores, limit=50, minimum=0):

    indices = np.argsort(
        -scores, kind="stable"
    )[:limit]

    return [
        int(i) for i in indices
        if scores[i] > minimum
    ]


def reciprocal_rank_fusion(rankings, k=60):

    combined = defaultdict(float)

    for ranking in rankings:

        for rank, index in enumerate(
            ranking, start=1
        ):

            combined[index] += 1 / (k + rank)

    return combined


def rerank(rankings, phrase):

    scores = reciprocal_rank_fusion(
        rankings
    )

    exact_matches = aliases.get(
        normalize(phrase), set()
    )

    for index in exact_matches:

        scores[index] += 1.0

    return sorted(
        scores,
        key=lambda index: (
            -scores[index],
            uris[index]
        )
    )


results = []
predictions = []
dataset_summary = []

files = sorted(
    DATA.glob("*test_annotations.csv")
)

if not files:

    raise FileNotFoundError(
        "Benchmark test files not found."
    )


for file in files:

    print("\nDATASET:", file.name)

    df = pd.read_csv(file).fillna("")

    required_columns = {
        "sentence", "span", "sub_span", "label"
    }

    # Corrected incompatible dataset handling

    if not required_columns.issubset(df.columns):

        print(
            f"Skipping {file.name}: incompatible columns."
        )

        print(
            "Available columns:",
            df.columns.tolist()
        )

        dataset_summary.append({
            "dataset": file.name,
            "original_records": len(df),
            "label_not_present": None,
            "unresolved_labels": None,
            "empty_phrases": None,
            "evaluated_records": 0,
            "status": "Excluded - incompatible schema"
        })

        continue

    df["record_id"] = df.index

    absent = df["label"].map(normalize).isin([
        "", "label not present"
    ])

    eligible = df.loc[~absent].copy()

    eligible["phrase"] = eligible.apply(
        lambda row: (
            str(row["sub_span"]).strip()
            or str(row["span"]).strip()
        ),
        axis=1
    )

    eligible["gold"] = eligible["label"].map(
        lambda label: sorted(
            preferred.get(
                normalize(label), set()
            )
        )
    )

    unresolved = int(
        eligible["gold"].map(len).eq(0).sum()
    )

    samples = eligible[
        eligible["gold"].map(len) > 0
    ].copy()

    empty = int(
        samples["phrase"].eq("").sum()
    )

    samples = samples[
        samples["phrase"].ne("")
    ].reset_index(drop=True)

    dataset_summary.append({
        "dataset": file.name,
        "original_records": len(df),
        "label_not_present": int(absent.sum()),
        "unresolved_labels": unresolved,
        "empty_phrases": empty,
        "evaluated_records": len(samples),
        "status": (
            "Evaluated" if len(samples)
            else "No eligible records"
        )
    })

    print("Original records:", len(df))
    print("Absent labels:", int(absent.sum()))
    print("Unresolved labels:", unresolved)
    print("Eligible records:", len(samples))

    if samples.empty:
        continue

    dataset_started = time.perf_counter()

    phrases = samples["phrase"].tolist()

    word_queries = word_vectorizer.transform(
        phrases
    )

    char_queries = char_vectorizer.transform(
        phrases
    )

    print("Generating phrase embeddings...")

    phrase_embeddings = engine.model.encode(
        phrases,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    contexts = [
        f"Skill: {row.phrase}. "
        f"Context: {row.sentence}"
        for row in samples.itertuples()
    ]

    print("Generating contextual embeddings...")

    context_embeddings = engine.model.encode(
        contexts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    rankings = {
        "Word TF-IDF": [],
        "Character TF-IDF": [],
        "MiniLM Phrase": [],
        "MiniLM Context": [],
        "Hybrid Fusion V2": [],
        "Contextual Hybrid V2": []
    }

    for start in range(0, len(samples), 32):

        end = start + 32

        word_scores = (
            word_queries[start:end]
            @ word_vectors.T
        ).toarray()

        char_scores = (
            char_queries[start:end]
            @ char_vectors.T
        ).toarray()

        phrase_scores = (
            phrase_embeddings[start:end]
            @ engine.embeddings.T
        )

        context_scores = (
            context_embeddings[start:end]
            @ engine.embeddings.T
        )

        for offset in range(len(word_scores)):

            index = start + offset

            phrase = phrases[index]

            word_rank = top_indices(
                word_scores[offset]
            )

            char_rank = top_indices(
                char_scores[offset]
            )

            semantic_rank = top_indices(
                phrase_scores[offset]
            )

            context_rank = top_indices(
                context_scores[offset]
            )

            hybrid_rank = rerank(
                [
                    word_rank,
                    char_rank,
                    semantic_rank
                ],
                phrase
            )

            contextual_rank = rerank(
                [
                    word_rank,
                    char_rank,
                    semantic_rank,
                    context_rank
                ],
                phrase
            )

            rankings["Word TF-IDF"].append(
                word_rank
            )

            rankings["Character TF-IDF"].append(
                char_rank
            )

            rankings["MiniLM Phrase"].append(
                semantic_rank
            )

            rankings["MiniLM Context"].append(
                context_rank
            )

            rankings["Hybrid Fusion V2"].append(
                hybrid_rank
            )

            rankings["Contextual Hybrid V2"].append(
                contextual_rank
            )

        if (start // 32) % 5 == 0:

            print(
                f"Processed {min(end, len(samples))}"
                f"/{len(samples)}",
                flush=True
            )


    for name, model_rankings in rankings.items():

        hits1 = []
        hits5 = []
        hits10 = []
        hits50 = []
        reciprocal_ranks = []

        for i, ranking in enumerate(
            model_rankings
        ):

            expected = set(
                samples.iloc[i]["gold"]
            )

            hit1 = int(
                bool(ranking)
                and ranking[0] in expected
            )

            hit5 = int(
                bool(
                    expected.intersection(
                        ranking[:5]
                    )
                )
            )

            hit10 = int(
                bool(
                    expected.intersection(
                        ranking[:10]
                    )
                )
            )

            hit50 = int(
                bool(
                    expected.intersection(
                        ranking[:50]
                    )
                )
            )

            rank = next(
                (
                    position
                    for position, candidate
                    in enumerate(
                        ranking[:5], start=1
                    )
                    if candidate in expected
                ),
                None
            )

            rr = 1 / rank if rank else 0

            hits1.append(hit1)
            hits5.append(hit5)
            hits10.append(hit10)
            hits50.append(hit50)
            reciprocal_ranks.append(rr)

            predictions.append({
                "dataset": file.name,
                "model": name,

                "record_id":
                    samples.iloc[i]["record_id"],

                "phrase": phrases[i],

                "expected_label":
                    samples.iloc[i]["label"],

                "predicted_label":
                    labels[ranking[0]]
                    if ranking else "",

                "predicted_uri":
                    uris[ranking[0]]
                    if ranking else "",

                "top5_labels": " | ".join(
                    labels[j]
                    for j in ranking[:5]
                ),

                "correct_at_1": hit1,
                "correct_at_5": hit5,
                "correct_at_10": hit10,
                "correct_at_50": hit50,

                "reciprocal_rank_at_5": rr
            })

        result = {
            "dataset": file.name,
            "model_name": name,
            "samples": len(samples),

            "accuracy_at_1":
                np.mean(hits1),

            "recall_at_5":
                np.mean(hits5),

            "recall_at_10":
                np.mean(hits10),

            "recall_at_50":
                np.mean(hits50),

            "mrr_at_5":
                np.mean(reciprocal_ranks)
        }

        results.append(result)

        print("\nMODEL:", name)

        for key, value in result.items():

            if key.startswith(
                ("accuracy", "recall", "mrr")
            ):

                print(key, ":", round(value, 4))

    print(
        "\nCombined dataset execution seconds:",
        round(
            time.perf_counter()
            - dataset_started, 4
        )
    )


# Save final results

results_df = pd.DataFrame(results)

summary_df = pd.DataFrame(dataset_summary)

summary_df.to_csv(
    RESULTS / "experiment_2_v2_dataset_summary.csv",
    index=False
)

if results_df.empty:

    raise RuntimeError(
        "No eligible benchmark records."
    )

results_df.to_csv(
    RESULTS / "experiment_2_v2_results.csv",
    index=False
)

pd.DataFrame(predictions).to_csv(
    RESULTS / "experiment_2_v2_predictions.csv",
    index=False
)


# Consistency validation

assert (
    results_df["accuracy_at_1"]
    <= results_df["recall_at_5"]
).all()

assert (
    results_df["recall_at_5"]
    <= results_df["recall_at_10"]
).all()

assert (
    results_df["recall_at_10"]
    <= results_df["recall_at_50"]
).all()


print("\n" + "=" * 65)

print("FINAL EXPERIMENT 2 V2 RESULTS")

print("=" * 65)

print(
    results_df.round(4).to_string(index=False)
)

print("\nDATASET ACCOUNTING")

print(
    summary_df.to_string(index=False)
)

print("\nConsistency checks: PASSED")

print(
    "\nTotal execution seconds:",
    round(time.perf_counter() - started, 4)
)

print("\nResults saved:", RESULTS)

print("EXPERIMENT 2 V2 COMPLETE")
