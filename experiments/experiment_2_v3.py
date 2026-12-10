
import sys
import time
import sqlite3
import unicodedata
import re
import json
import joblib

import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit

from sentence_transformers import CrossEncoder


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from semantic_engine import SemanticEngine


DB_PATH = ROOT / "database" / "skillbridge.db"

DATA = ROOT / "datasets" / "processed" / "esco_benchmark"

RESULTS = ROOT / "results" / "experiment_2_v3"

RESULTS.mkdir(parents=True, exist_ok=True)

TOP_K = 20

BATCH_SIZE = 32

SEED = 42

started = time.perf_counter()


def normalize(text):

    text = unicodedata.normalize(
        "NFKC", str(text)
    ).casefold()

    return re.sub(r"\s+", " ", text).strip()


print("=" * 65)
print("EXPERIMENT 2 - SUPERVISED COMPETENCY RANKING")
print("=" * 65)


# 1. Initialize pretrained models

engine = SemanticEngine()

print("\nLoading Cross-Encoder...")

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


# 2. Load ESCO vocabulary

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


# 3. Create lexical retrieval models

print("\nBuilding lexical vocabulary...")

word_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True,
    token_pattern=r"(?u)\b\w[\w+#.-]*",
    dtype=np.float32
)

word_vectors = word_vectorizer.fit_transform(
    documents
)

char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(2, 5),
    sublinear_tf=True,
    dtype=np.float32
)

char_vectors = char_vectorizer.fit_transform(
    documents
)


# 4. Load benchmark annotations

dataset_accounting = []


def load_dataset(filename, split):

    path = DATA / filename

    raw = pd.read_csv(path).fillna("")

    required = {
        "sentence", "span", "sub_span", "label"
    }

    if not required.issubset(raw.columns):

        raise ValueError(
            f"Incompatible dataset: {filename}"
        )

    raw["record_id"] = raw.index

    absent = raw["label"].map(normalize).isin([
        "",
        "label not present"
    ])

    df = raw.loc[~absent].copy()

    df["phrase"] = df.apply(
        lambda row: (
            str(row["sub_span"]).strip()
            or str(row["span"]).strip()
        ),
        axis=1
    )

    df["gold"] = df["label"].map(
        lambda label: sorted(
            preferred.get(
                normalize(label), set()
            )
        )
    )

    unresolved = int(
        df["gold"].map(len).eq(0).sum()
    )

    df = df[
        df["gold"].map(len) > 0
    ].copy()

    empty = int(df["phrase"].eq("").sum())

    df = df[
        df["phrase"].ne("")
    ].copy()

    df["dataset"] = filename

    df["split"] = split

    df["sentence_key"] = (
        df["sentence"].map(normalize)
    )

    dataset_accounting.append({

        "dataset": filename,

        "split": split,

        "original_records": len(raw),

        "absent_labels": int(absent.sum()),

        "unresolved_labels": unresolved,

        "empty_phrases": empty,

        "eligible_records": len(df)
    })

    return df.reset_index(drop=True)


development = pd.concat([

    load_dataset(
        "house_validation_annotations.csv",
        "development"
    ),

    load_dataset(
        "tech_validation_annotations.csv",
        "development"
    )

], ignore_index=True)


test_house = load_dataset(
    "house_test_annotations.csv",
    "test"
)

test_tech = load_dataset(
    "tech_test_annotations.csv",
    "test"
)

test = pd.concat(
    [test_house, test_tech],
    ignore_index=True
)


# 5. Prevent exact-sentence leakage

test_sentences = set()

for filename in [

    "house_test_annotations.csv",

    "tech_test_annotations.csv",

    "techwolf_test_annotations.csv"
]:

    path = DATA / filename

    if path.exists():

        raw = pd.read_csv(path).fillna("")

        test_sentences.update(

            raw["sentence"].map(normalize)
        )


overlap = development[
    development["sentence_key"].isin(
        test_sentences
    )
].copy()

overlap_count = len(overlap)

development = development[
    ~development["sentence_key"].isin(
        test_sentences
    )
].copy()

development = development.drop_duplicates(
    subset=[
        "sentence_key",
        "phrase",
        "label"
    ]
).reset_index(drop=True)

assert not (

    set(development["sentence_key"])

    & test_sentences
)


# 6. Create grouped development splits

splitter = GroupShuffleSplit(

    n_splits=1,

    test_size=0.25,

    random_state=SEED
)

train_index, tune_index = next(

    splitter.split(

        development,

        groups=development["sentence_key"]
    )
)

train = development.iloc[
    train_index
].reset_index(drop=True)

tune = development.iloc[
    tune_index
].reset_index(drop=True)


assert not (

    set(train["sentence_key"])

    & set(tune["sentence_key"])
)


print("\nDATASET SPLITS")

print(
    "Overlapping development records removed:",
    overlap_count
)

print("Development training:", len(train))

print("Development tuning:", len(tune))

print("HOUSE test:", len(test_house))

print("TECH test:", len(test_tech))


split_records = []

for name, frame in [

    ("train", train),

    ("tune", tune),

    ("test", test)
]:

    for row in frame.itertuples():

        split_records.append({

            "split": name,

            "dataset": row.dataset,

            "record_id": row.record_id,

            "sentence_key": row.sentence_key
        })


pd.DataFrame(split_records).to_csv(

    RESULTS / "experiment_2_v3_splits.csv",

    index=False
)


# 7. Candidate retrieval functions

def top_indices(scores, limit=50):

    indices = np.argsort(
        -scores, kind="stable"
    )[:limit]

    return [
        int(i) for i in indices
        if scores[i] > 0
    ]


def fusion(rankings, phrase):

    scores = defaultdict(float)

    for ranking in rankings:

        for rank, index in enumerate(
            ranking, start=1
        ):

            scores[index] += 1 / (60 + rank)

    for index in aliases.get(
        normalize(phrase), set()
    ):

        scores[index] += 1.0

    ranking = sorted(

        scores,

        key=lambda index: (
            -scores[index],
            uris[index]
        )
    )

    return ranking, scores


# 8. Candidate feature generation

FEATURES = [

    "word_similarity",

    "character_similarity",

    "phrase_semantic_similarity",

    "context_semantic_similarity",

    "exact_preferred_label",

    "exact_alias",

    "fusion_score",

    "reciprocal_candidate_rank",

    "cross_encoder_score"
]


def build_examples(frame, split_name):

    print("\nBuilding features:", split_name)

    phrases = frame["phrase"].tolist()

    sentences = frame["sentence"].tolist()

    word_queries = word_vectorizer.transform(
        phrases
    )

    char_queries = char_vectorizer.transform(
        phrases
    )

    phrase_embeddings = engine.model.encode(

        phrases,

        batch_size=BATCH_SIZE,

        normalize_embeddings=True,

        show_progress_bar=True
    )

    contexts = [

        f"Skill: {phrase}. Context: {sentence}"

        for phrase, sentence in zip(
            phrases, sentences
        )
    ]

    context_embeddings = engine.model.encode(

        contexts,

        batch_size=BATCH_SIZE,

        normalize_embeddings=True,

        show_progress_bar=True
    )

    examples = []

    for start in range(
        0, len(frame), BATCH_SIZE
    ):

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

        for offset in range(len(word_scores)):

            i = start + offset

            row = frame.iloc[i]

            phrase = phrases[i]

            sentence = sentences[i]

            w = word_scores[offset]

            c = char_scores[offset]

            p = phrase_scores[offset]

            ctx = context_scores[offset]

            ranking, fusion_scores = fusion(

                [

                    top_indices(w),

                    top_indices(c),

                    top_indices(p),

                    top_indices(ctx)
                ],

                phrase
            )

            candidates = ranking[:TOP_K]

            normalized = normalize(phrase)

            exact_labels = preferred.get(
                normalized, set()
            )

            exact_aliases = aliases.get(
                normalized, set()
            )

            query = (

                f"Competency: {phrase}. "

                f"Context: {sentence}"
            )

            pairs = [

                (

                    query,

                    f"{labels[j]}. "
                    f"{str(descriptions[j])[:500]}"
                )

                for j in candidates
            ]

            if pairs:

                ce_scores = np.asarray(

                    cross_encoder.predict(

                        pairs,

                        batch_size=BATCH_SIZE,

                        show_progress_bar=False
                    )

                ).reshape(-1)

            else:

                ce_scores = np.array([])

            assert len(ce_scores) == len(candidates)

            assert np.isfinite(ce_scores).all()

            features = []

            targets = []

            gold = set(row["gold"])

            for rank, j in enumerate(
                candidates, start=1
            ):

                features.append([

                    float(w[j]),

                    float(c[j]),

                    float(p[j]),

                    float(ctx[j]),

                    int(j in exact_labels),

                    int(j in exact_aliases),

                    float(fusion_scores[j]),

                    1 / rank,

                    float(ce_scores[rank - 1])
                ])

                targets.append(
                    int(j in gold)
                )

            matrix = np.asarray(

                features,

                dtype=np.float32

            ).reshape(-1, len(FEATURES))

            examples.append({

                "dataset": row["dataset"],

                "record_id": int(row["record_id"]),

                "phrase": phrase,

                "sentence": sentence,

                "label": row["label"],

                "gold": gold,

                "ranking": ranking,

                "candidates": candidates,

                "features": matrix,

                "targets": np.asarray(targets)
            })

            if (i + 1) % 25 == 0:

                print(

                    split_name,

                    f"{i + 1}/{len(frame)}",

                    flush=True
                )

    return examples


# 9. Build development features only

train_examples = build_examples(
    train,
    "TRAIN"
)

tune_examples = build_examples(
    tune,
    "TUNE"
)


def training_arrays(examples):

    matrices = []

    targets = []

    weights = []

    for example in examples:

        y = example["targets"]

        positive = int(y.sum())

        negative = len(y) - positive

        # Skip training groups in which the
        # retrieval stage missed the gold label.

        if positive == 0 or negative == 0:

            continue

        matrices.append(
            example["features"]
        )

        targets.append(y)

        weights.extend([

            0.5 / positive
            if target == 1

            else 0.5 / negative

            for target in y
        ])

    if not matrices:

        raise RuntimeError(
            "No usable training candidate groups."
        )

    return (

        np.vstack(matrices),

        np.concatenate(targets),

        np.asarray(weights),

        len(matrices)
    )


X_train, y_train, weights, usable_groups = (
    training_arrays(train_examples)
)

print("\nTRAINING INFORMATION")

print("Usable query groups:", usable_groups)

print("Candidate pairs:", len(y_train))

print("Positive pairs:", int(y_train.sum()))


# 10. Define supervised ranking

def supervised_ranking(example, model, columns=None):

    candidates = example["candidates"]

    ranking = example["ranking"]

    if not candidates:

        return ranking

    scores = model.decision_function(
        example["features"] if columns is None else example["features"][:, columns]
    )

    reranked = [

        candidate

        for candidate, score in sorted(

            zip(candidates, scores),

            key=lambda item: -float(item[1])
        )
    ]

    output = reranked + ranking[TOP_K:]

    assert len(output) == len(ranking)

    assert set(output) == set(ranking)

    return output


def cross_encoder_ranking(example):

    candidates = example["candidates"]

    if not candidates:

        return example["ranking"]

    scores = example["features"][:, -1]

    output = [

        candidate

        for candidate, score in sorted(

            zip(candidates, scores),

            key=lambda item: -float(item[1])
        )
    ]

    return output + example["ranking"][TOP_K:]


# 11. Evaluation metrics

def calculate_metrics(examples, rankings):

    values = []

    for example, ranking in zip(
        examples, rankings
    ):

        gold = example["gold"]

        record = {}

        for k in [1, 5, 10, 20, 50]:

            record[f"hit_at_{k}"] = int(

                bool(
                    gold.intersection(
                        ranking[:k]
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

                if candidate in gold
            ),

            None
        )

        record["mrr_at_5"] = (
            1 / rank if rank else 0
        )

        values.append(record)

    data = pd.DataFrame(values)

    return {

        "samples": len(data),

        "accuracy_at_1":
            float(data["hit_at_1"].mean()),

        "recall_at_5":
            float(data["hit_at_5"].mean()),

        "recall_at_10":
            float(data["hit_at_10"].mean()),

        "recall_at_20":
            float(data["hit_at_20"].mean()),

        "recall_at_50":
            float(data["hit_at_50"].mean()),

        "mrr_at_5":
            float(data["mrr_at_5"].mean())
    }


# 12. Select hyperparameters on tuning data

tuning_results = []
variants = {
    "all_features": list(range(len(FEATURES))),
    "no_reciprocal_rank": [i for i, f in enumerate(FEATURES) if f != "reciprocal_candidate_rank"],
    "no_rank_priors": [i for i, f in enumerate(FEATURES) if f not in {"reciprocal_candidate_rank", "fusion_score"}],
    "no_cross_encoder": [i for i, f in enumerate(FEATURES) if f != "cross_encoder_score"],
}

def make_model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=SEED))

best_score = (-1, -1)
best_variant = None
best_c = None
for name, columns in variants.items():
    for c in [0.1, 1.0, 10.0]:
        model = make_model(c)
        model.fit(X_train[:, columns], y_train, logisticregression__sample_weight=weights)
        metrics = calculate_metrics(tune_examples, [supervised_ranking(e, model, columns) for e in tune_examples])
        tuning_results.append({"variant": name, "C": c, **metrics})
        score = (metrics["accuracy_at_1"], metrics["mrr_at_5"])
        print(name, c, score, flush=True)
        if score > best_score:
            best_score, best_variant, best_c = score, name, c

pd.DataFrame(tuning_results).to_csv(RESULTS / "experiment_2_v3_tuning.csv", index=False)
best_columns = variants[best_variant]
all_dev = train_examples + tune_examples
X_dev, y_dev, dev_weights, dev_groups = training_arrays(all_dev)
final_model = make_model(best_c)
final_model.fit(X_dev[:, best_columns], y_dev, logisticregression__sample_weight=dev_weights)
print("Selected on development only:", best_variant, best_c, best_score)
joblib.dump({"model": final_model, "features": [FEATURES[i] for i in best_columns], "feature_indices": best_columns, "top_k": TOP_K, "selected_c": best_c, "random_seed": SEED}, RESULTS / "experiment_2_v3_model.joblib")

# 14. Evaluate frozen model on benchmark tests

test_examples = build_examples(

    test,

    "TEST"
)

results = []

predictions = []


for dataset_name in [

    "house_test_annotations.csv",

    "tech_test_annotations.csv",

    "Overall"
]:

    examples = [

        example

        for example in test_examples

        if dataset_name == "Overall"

        or example["dataset"] == dataset_name
    ]

    comparisons = {

        "Contextual Hybrid V2": [

            example["ranking"]

            for example in examples
        ],

        "Cross-Encoder Reranker": [

            cross_encoder_ranking(example)

            for example in examples
        ],

        "Selected Ablation Ranker": [

            supervised_ranking(
                example, final_model, best_columns
            )

            for example in examples
        ]
    }

    for model_name, rankings in comparisons.items():

        metrics = calculate_metrics(

            examples,

            rankings
        )

        results.append({

            "dataset": dataset_name,

            "model_name": model_name,

            **metrics
        })

        if dataset_name == "Overall":

            continue

        for example, ranking in zip(
            examples, rankings
        ):

            gold = example["gold"]

            record = {

                "dataset": example["dataset"],

                "model_name": model_name,

                "record_id": example["record_id"],

                "phrase": example["phrase"],

                "expected_label": example["label"],

                "predicted_label":

                    labels[ranking[0]]
                    if ranking else "",

                "predicted_uri":

                    uris[ranking[0]]
                    if ranking else "",

                "top5_labels": " | ".join(

                    labels[j]

                    for j in ranking[:5]
                )
            }

            for k in [1, 5, 10, 20, 50]:

                record[f"correct_at_{k}"] = int(

                    bool(
                        gold.intersection(
                            ranking[:k]
                        )
                    )
                )

            predictions.append(record)


# 15. Save experimental results

results_df = pd.DataFrame(results)

predictions_df = pd.DataFrame(predictions)

results_df.to_csv(

    RESULTS / "experiment_2_v3_results.csv",

    index=False
)

predictions_df.to_csv(

    RESULTS / "experiment_2_v3_predictions.csv",

    index=False
)

pd.DataFrame(dataset_accounting).to_csv(

    RESULTS / "experiment_2_v3_dataset_summary.csv",

    index=False
)


# Paired Top-1 outcomes (same benchmark records).
paired = predictions_df.pivot(index=["dataset", "record_id"], columns="model_name", values="correct_at_1")
transitions = pd.crosstab(paired["Contextual Hybrid V2"], paired["Selected Ablation Ranker"])
transitions.to_csv(RESULTS / "experiment_2_v3_top1_transitions.csv")
print("Paired Top-1 transitions (baseline rows, selected model columns):")
print(transitions)

# 16. Save learned feature coefficients

coefficients = final_model.named_steps[
    "logisticregression"
].coef_[0]

feature_summary = pd.DataFrame({

    "feature": [FEATURES[i] for i in best_columns],

    "standardized_coefficient": coefficients
})

feature_summary.to_csv(

    RESULTS / "experiment_2_v3_features.csv",

    index=False
)


# 17. Check retrieval consistency

for dataset_name in results_df["dataset"].unique():

    subset = results_df[

        results_df["dataset"] == dataset_name
    ]

    assert np.allclose(

        subset["recall_at_20"],

        subset["recall_at_20"].iloc[0]
    )

    assert np.allclose(

        subset["recall_at_50"],

        subset["recall_at_50"].iloc[0]
    )


metric_columns = [

    "accuracy_at_1",

    "recall_at_5",

    "recall_at_10",

    "recall_at_20",

    "recall_at_50"
]

for a, b in zip(
    metric_columns,
    metric_columns[1:]
):

    assert (

        results_df[a] <= results_df[b]

    ).all()


# 18. Research metadata

metadata = {

    "development_train_records": len(train),

    "development_tune_records": len(tune),

    "development_overlap_removed": overlap_count,

    "test_records": len(test),

    "training_candidate_groups": dev_groups,

    "training_candidate_pairs": len(y_dev),

    "selected_c": best_c,
    "selected_variant": best_variant,

    "reranking_top_k": TOP_K,

    "exact_sentence_overlap_removed": True,

    "test_annotations_used_for_model_fitting": False,

    "fresh_independent_holdout": False,

    "esco_priors_used": False,

    "techwolf_evaluated": False,

    "execution_time_seconds":

        time.perf_counter() - started
}

with open(

    RESULTS / "experiment_2_v3_metadata.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        metadata,

        file,

        indent=4
    )


# 19. Display final results

print("\n" + "=" * 65)

print("FINAL SUPERVISED RANKING RESULTS")

print("=" * 65)

print(

    results_df.round(4).to_string(
        index=False
    )
)

print("\nLEARNED FEATURE COEFFICIENTS")

print(

    feature_summary.round(4).to_string(
        index=False
    )
)

print("\nEXPERIMENT METADATA")

for key, value in metadata.items():

    print(key, ":", value)


print("\nConsistency checks: PASSED")

print("\nResults saved:", RESULTS)

print("\nEXPERIMENT 2 SUPERVISED COMPLETE")
