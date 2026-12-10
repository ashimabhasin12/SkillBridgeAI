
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
from sentence_transformers import CrossEncoder


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from semantic_engine import SemanticEngine


DB_PATH = ROOT / "database" / "skillbridge.db"

DATA = ROOT / "datasets" / "processed" / "esco_benchmark"

RESULTS = ROOT / "results" / "version_2"

RESULTS.mkdir(parents=True, exist_ok=True)

TOP_K = 20

BATCH_SIZE = 32


def normalize(text):

    text = unicodedata.normalize(
        "NFKC", str(text)
    ).casefold()

    return re.sub(
        r"\s+", " ", text
    ).strip()


print("=" * 65)
print("EXPERIMENT 2 - CROSS-ENCODER RERANKING")
print("=" * 65)

started = time.perf_counter()


# 1. Initialize semantic and reranking models

engine = SemanticEngine()

print("\nLoading Cross-Encoder reranker...")

cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu",
    max_length=256
)

labels = engine.skills["preferredLabel"].tolist()

uris = engine.skills["conceptUri"].tolist()

descriptions = engine.skills["description"].tolist()

uri_index = {
    uri: i for i, uri in enumerate(uris)
}


# 2. Load ESCO knowledge vocabulary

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


# 3. Generate lexical features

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


# 4. Candidate retrieval functions

def top_indices(
    scores,
    limit=50,
    minimum=0
):

    indices = np.argsort(
        -scores,
        kind="stable"
    )[:limit]

    return [
        int(i)
        for i in indices
        if scores[i] > minimum
    ]


def reciprocal_rank_fusion(
    rankings,
    k=60
):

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


# 5. Cross-Encoder candidate reranking

def cross_encoder_rerank(
    phrase,
    sentence,
    ranking,
    top_k=TOP_K
):

    candidates = ranking[:top_k]

    if not candidates:
        return ranking

    query = (
        f"Competency: {phrase}. "
        f"Context: {sentence}"
    )

    pairs = []

    for index in candidates:

        document = (
            f"{labels[index]}. "
            f"{str(descriptions[index])[:500]}"
        )

        pairs.append(
            (query, document)
        )

    scores = cross_encoder.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False
    )

    scores = np.asarray(scores).reshape(-1)

    if len(scores) != len(candidates):

        raise RuntimeError(
            "Unexpected Cross-Encoder score count."
        )

    if not np.isfinite(scores).all():

        raise RuntimeError(
            "Invalid Cross-Encoder scores."
        )

    reranked = [
        index
        for index, score in sorted(
            zip(candidates, scores),
            key=lambda item: -float(item[1])
        )
    ]

    final_ranking = (
        reranked + ranking[top_k:]
    )

    assert set(final_ranking) == set(ranking)

    assert len(final_ranking) == len(ranking)

    return final_ranking


# 6. Load benchmark datasets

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

    print("\n" + "=" * 65)

    print("DATASET:", file.name)

    print("=" * 65)

    df = pd.read_csv(file).fillna("")

    required_columns = {
        "sentence",
        "span",
        "sub_span",
        "label"
    }

    # Skip incompatible datasets and document exclusions.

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
            "status":
                "Excluded - incompatible schema"
        })

        continue

    df["record_id"] = df.index

    absent = df["label"].map(normalize).isin([
        "",
        "label not present"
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
                normalize(label),
                set()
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
            "Evaluated"
            if len(samples)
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

    sentences = samples["sentence"].tolist()

    word_queries = word_vectorizer.transform(
        phrases
    )

    char_queries = char_vectorizer.transform(
        phrases
    )


    # 7. Generate semantic embeddings

    print("\nGenerating phrase embeddings...")

    phrase_embeddings = engine.model.encode(
        phrases,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    contexts = [
        f"Skill: {row.phrase}. "
        f"Context: {row.sentence}"
        for row in samples.itertuples()
    ]

    print("\nGenerating contextual embeddings...")

    context_embeddings = engine.model.encode(
        contexts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True
    )


    # 8. Register all comparison models

    rankings = {
        "Word TF-IDF": [],
        "Character TF-IDF": [],
        "MiniLM Phrase": [],
        "MiniLM Context": [],
        "Hybrid Fusion V2": [],
        "Contextual Hybrid V2": [],
        "Cross-Encoder Reranker": []
    }

    retrieval_seconds = 0.0

    reranking_seconds = 0.0

    total_pairs = 0


    # 9. Retrieve candidates

    print("\nStarting candidate retrieval and reranking...")

    for start in range(
        0, len(samples), BATCH_SIZE
    ):

        batch_started = time.perf_counter()

        end = start + BATCH_SIZE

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

        retrieval_seconds += (
            time.perf_counter() - batch_started
        )

        for offset in range(len(word_scores)):

            retrieval_started = time.perf_counter()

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

            retrieval_seconds += (
                time.perf_counter()
                - retrieval_started
            )


            # 10. Execute Cross-Encoder reranking

            rerank_started = time.perf_counter()

            reranked = cross_encoder_rerank(
                phrase=phrase,
                sentence=sentences[index],
                ranking=contextual_rank,
                top_k=TOP_K
            )

            reranking_seconds += (
                time.perf_counter()
                - rerank_started
            )

            total_pairs += min(
                TOP_K,
                len(contextual_rank)
            )

            rankings["Cross-Encoder Reranker"].append(
                reranked
            )

            if (index + 1) % 25 == 0:

                print(
                    f"Processed {index + 1}"
                    f"/{len(samples)}",
                    flush=True
                )


    # Confirm every model evaluated every record.

    for name, model_rankings in rankings.items():

        assert len(model_rankings) == len(samples), (
            f"Incomplete predictions: {name}"
        )


    # 11. Calculate evaluation metrics

    for name, model_rankings in rankings.items():

        hits1 = []

        hits5 = []

        hits10 = []

        hits20 = []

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

            hit20 = int(
                bool(
                    expected.intersection(
                        ranking[:20]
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
                        ranking[:5],
                        start=1
                    )
                    if candidate in expected
                ),
                None
            )

            rr = 1 / rank if rank else 0

            hits1.append(hit1)

            hits5.append(hit5)

            hits10.append(hit10)

            hits20.append(hit20)

            hits50.append(hit50)

            reciprocal_ranks.append(rr)

            predictions.append({

                "dataset": file.name,

                "model": name,

                "record_id":
                    samples.iloc[i]["record_id"],

                "phrase": phrases[i],

                "sentence": sentences[i],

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

                "top20_labels": " | ".join(
                    labels[j]
                    for j in ranking[:20]
                ),

                "correct_at_1": hit1,

                "correct_at_5": hit5,

                "correct_at_10": hit10,

                "correct_at_20": hit20,

                "correct_at_50": hit50,

                "reciprocal_rank_at_5": rr
            })

        result = {

            "dataset": file.name,

            "model_name": name,

            "samples": len(samples),

            "accuracy_at_1":
                float(np.mean(hits1)),

            "recall_at_5":
                float(np.mean(hits5)),

            "recall_at_10":
                float(np.mean(hits10)),

            "recall_at_20":
                float(np.mean(hits20)),

            "recall_at_50":
                float(np.mean(hits50)),

            "mrr_at_5":
                float(np.mean(reciprocal_ranks))
        }

        results.append(result)

        print("\nMODEL:", name)

        for key, value in result.items():

            if key.startswith(
                ("accuracy", "recall", "mrr")
            ):

                print(
                    key, ":",
                    round(value, 4)
                )


    print("\nDATASET EXECUTION STATISTICS")

    print(
        "Candidate retrieval seconds:",
        round(retrieval_seconds, 4)
    )

    print(
        "Cross-Encoder reranking seconds:",
        round(reranking_seconds, 4)
    )

    print(
        "Cross-Encoder evaluated pairs:",
        total_pairs
    )

    print(
        "Total dataset execution seconds:",
        round(
            time.perf_counter()
            - dataset_started,
            4
        )
    )

    dataset_summary[-1].update({
        "retrieval_seconds": retrieval_seconds,
        "reranking_seconds": reranking_seconds,
        "cross_encoder_pairs": total_pairs,
        "reranking_top_k": TOP_K
    })


# 12. Prepare final results

results_df = pd.DataFrame(results)

summary_df = pd.DataFrame(dataset_summary)

predictions_df = pd.DataFrame(predictions)

if results_df.empty:

    raise RuntimeError(
        "No eligible benchmark records."
    )


# 13. Validate ranking consistency

metric_columns = [
    "accuracy_at_1",
    "recall_at_5",
    "recall_at_10",
    "recall_at_20",
    "recall_at_50"
]

for column in metric_columns:

    assert results_df[column].between(
        0, 1
    ).all()

for first, second in zip(
    metric_columns,
    metric_columns[1:]
):

    assert (
        results_df[first]
        <= results_df[second]
    ).all()


# Reranking the first 20 candidates must
# preserve Recall@20 and Recall@50.

for dataset in results_df["dataset"].unique():

    subset = results_df[
        results_df["dataset"] == dataset
    ].set_index("model_name")

    original = subset.loc[
        "Contextual Hybrid V2"
    ]

    improved = subset.loc[
        "Cross-Encoder Reranker"
    ]

    assert np.isclose(
        original["recall_at_20"],
        improved["recall_at_20"]
    )

    assert np.isclose(
        original["recall_at_50"],
        improved["recall_at_50"]
    )


# 14. Save separate result files

results_df.to_csv(
    RESULTS / "experiment_2_reranker_results.csv",
    index=False
)

predictions_df.to_csv(
    RESULTS / "experiment_2_reranker_predictions.csv",
    index=False
)

summary_df.to_csv(
    RESULTS / "experiment_2_reranker_dataset_summary.csv",
    index=False
)


# 15. Generate direct comparison

comparison = results_df[
    results_df["model_name"].isin([
        "Contextual Hybrid V2",
        "Cross-Encoder Reranker"
    ])
].copy()

comparison.to_csv(
    RESULTS / "experiment_2_reranker_comparison.csv",
    index=False
)


print("\n" + "=" * 65)

print("FINAL EXPERIMENT 2 RERANKING RESULTS")

print("=" * 65)

print(
    results_df.round(4).to_string(
        index=False
    )
)

print("\nDIRECT RERANKING COMPARISON")

print(
    comparison.round(4).to_string(
        index=False
    )
)

print("\nDATASET ACCOUNTING")

print(
    summary_df.to_string(
        index=False
    )
)

print("\nConsistency checks: PASSED")

print(
    "\nTotal execution seconds:",
    round(
        time.perf_counter() - started,
        4
    )
)

print("\nResults saved:", RESULTS)

print("\nEXPERIMENT 2 RERANKER COMPLETE")
