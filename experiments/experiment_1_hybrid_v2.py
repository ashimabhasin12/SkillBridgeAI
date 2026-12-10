
import json
import time
import hashlib

import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import hstack, csr_matrix

from sentence_transformers import SentenceTransformer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "datasets" / "processed" / "skillspan"

RESULTS = ROOT / "results" / "version_2"

RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_dataset(path):

    raw = path.read_text(
        encoding="utf-8"
    ).strip()

    if raw.startswith("["):

        records = json.loads(raw)

    else:

        records = [
            json.loads(line)
            for line in raw.splitlines()
            if line.strip()
        ]

    rows = []

    for index, record in enumerate(records):

        text = " ".join(record["tokens"])

        tags = (
            record["tags_skill"]
            + record["tags_knowledge"]
        )

        fingerprint = hashlib.sha256(
            " ".join(
                text.casefold().split()
            ).encode("utf-8")
        ).hexdigest()

        rows.append({
            "record_id": record.get("idx", index),
            "source": record.get("source", ""),
            "text": text,
            "actual": int(
                any(tag != "O" for tag in tags)
            ),
            "fingerprint": fingerprint
        })

    return pd.DataFrame(rows)


print("=" * 65)
print("EXPERIMENT 1 - SUPERVISED HYBRID V2")
print("=" * 65)

started = time.perf_counter()

train = load_dataset(DATA / "train.json")

test = load_dataset(DATA / "test.json")

test_keys = set(test["fingerprint"])

train = train[
    ~train["fingerprint"].isin(test_keys)
].drop_duplicates(
    subset=["fingerprint"]
)

dev_path = next(
    (
        DATA / name
        for name in [
            "dev.json",
            "validation.json",
            "valid.json"
        ]
        if (DATA / name).exists()
    ),
    None
)

if dev_path:

    validation = load_dataset(dev_path)

    validation = validation[
        ~validation["fingerprint"].isin(test_keys)
    ].drop_duplicates(
        subset=["fingerprint"]
    )

    train = train[
        ~train["fingerprint"].isin(
            validation["fingerprint"]
        )
    ]

else:

    train, validation = train_test_split(
        train,
        test_size=0.20,
        random_state=SEED,
        stratify=train["actual"]
    )


assert not (
    set(train["fingerprint"])
    & set(test["fingerprint"])
)

assert not (
    set(validation["fingerprint"])
    & set(test["fingerprint"])
)

assert not (
    set(train["fingerprint"])
    & set(validation["fingerprint"])
)

print("Training samples:", len(train))
print("Validation samples:", len(validation))
print("Test samples:", len(test))


# 1. Word-level lexical features

print("\nGenerating word-level TF-IDF...")

word_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_features=50000,
    sublinear_tf=True,
    dtype=np.float32
)

word_train = word_vectorizer.fit_transform(
    train["text"]
)

word_val = word_vectorizer.transform(
    validation["text"]
)


# 2. Character-level lexical features

print("\nGenerating character-level TF-IDF...")

char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=3,
    max_features=80000,
    sublinear_tf=True,
    dtype=np.float32
)

char_train = char_vectorizer.fit_transform(
    train["text"]
)

char_val = char_vectorizer.transform(
    validation["text"]
)


# 3. Contextual MiniLM features

print("\nLoading MiniLM...")

encoder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


def encode(data):

    return encoder.encode(
        data["text"].tolist(),
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype(np.float32)


print("\nEncoding training sentences...")

semantic_train = csr_matrix(
    encode(train)
)

print("\nEncoding validation sentences...")

semantic_val = csr_matrix(
    encode(validation)
)


# 4. Feature fusion

def combine(word, char, semantic, weight):

    return hstack([
        word,
        char,
        semantic * weight
    ], format="csr")


y_train = train["actual"].to_numpy()

y_val = validation["actual"].to_numpy()


def select_threshold(scores, labels):

    thresholds = np.unique(
        np.quantile(
            scores,
            np.linspace(0, 1, 101)
        )
    )

    best_threshold = None
    best_f1 = -1

    for threshold in thresholds:

        predicted = (
            scores >= threshold
        ).astype(int)

        score = f1_score(
            labels,
            predicted,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_f1


# 5. Validation-only model selection

validation_results = []
trained_models = []

for semantic_weight in [1.0, 2.0, 4.0]:

    X_train = combine(
        word_train,
        char_train,
        semantic_train,
        semantic_weight
    )

    X_val = combine(
        word_val,
        char_val,
        semantic_val,
        semantic_weight
    )

    for c_value in [0.1, 1.0, 10.0]:

        classifiers = {

            "Hybrid Linear SVM": LinearSVC(
                C=c_value,
                class_weight="balanced",
                max_iter=10000,
                random_state=SEED
            ),

            "Hybrid Logistic Regression":
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=SEED
                )
        }

        for name, classifier in classifiers.items():

            print(
                "\nTraining:", name,
                "| Semantic weight:", semantic_weight,
                "| C:", c_value,
                flush=True
            )

            model_started = time.perf_counter()

            classifier.fit(X_train, y_train)

            scores = classifier.decision_function(
                X_val
            )

            threshold, val_f1 = select_threshold(
                scores, y_val
            )

            record = {
                "model_name": name,
                "semantic_weight": semantic_weight,
                "C": c_value,
                "threshold": threshold,
                "validation_f1": val_f1,
                "training_seconds":
                    time.perf_counter() - model_started
            }

            validation_results.append(record)

            trained_models.append({
                **record,
                "classifier": classifier
            })

            print(
                "Validation F1:",
                round(val_f1, 4)
            )


pd.DataFrame(validation_results).to_csv(
    RESULTS / "experiment_1_hybrid_validation.csv",
    index=False
)


# 6. Select the best configuration
# using validation performance only.

best = max(
    trained_models,
    key=lambda item: item["validation_f1"]
)

print("\nSELECTED CONFIGURATION")

for key, value in best.items():

    if key != "classifier":

        print(key, ":", value)


# 7. Final benchmark evaluation

print("\nPreparing test features...")

test_started = time.perf_counter()

word_test = word_vectorizer.transform(
    test["text"]
)

char_test = char_vectorizer.transform(
    test["text"]
)

semantic_test = csr_matrix(
    encode(test)
)

X_test = combine(
    word_test,
    char_test,
    semantic_test,
    best["semantic_weight"]
)

y_test = test["actual"].to_numpy()

scores = best["classifier"].decision_function(
    X_test
)

predicted = (
    scores >= best["threshold"]
).astype(int)

test_seconds = (
    time.perf_counter() - test_started
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    predicted,
    labels=[0, 1]
).ravel()

result = {
    "model_name": best["model_name"],
    "semantic_weight": best["semantic_weight"],
    "C": best["C"],
    "threshold": best["threshold"],
    "validation_f1": best["validation_f1"],

    "training_samples": len(train),
    "validation_samples": len(validation),
    "test_samples": len(test),

    "precision_score": precision_score(
        y_test, predicted, zero_division=0
    ),

    "recall_score": recall_score(
        y_test, predicted, zero_division=0
    ),

    "f1_score": f1_score(
        y_test, predicted, zero_division=0
    ),

    "accuracy": accuracy_score(
        y_test, predicted
    ),

    "true_positives": int(tp),
    "false_positives": int(fp),
    "true_negatives": int(tn),
    "false_negatives": int(fn),

    "test_execution_seconds": test_seconds,

    "total_execution_seconds":
        time.perf_counter() - started
}


pd.DataFrame([result]).to_csv(
    RESULTS / "experiment_1_hybrid_v2_results.csv",
    index=False
)


# 8. Save individual predictions

predictions = test[[
    "record_id",
    "source",
    "text",
    "actual"
]].copy()

predictions["predicted"] = predicted

predictions["decision_score"] = scores

predictions.to_csv(
    RESULTS / "experiment_1_hybrid_v2_predictions.csv",
    index=False
)


# 9. Evaluate individual sources

source_results = []

for source in test["source"].unique():

    mask = (
        test["source"].to_numpy() == source
    )

    source_results.append({
        "source": source,
        "samples": int(mask.sum()),

        "precision": precision_score(
            y_test[mask],
            predicted[mask],
            zero_division=0
        ),

        "recall": recall_score(
            y_test[mask],
            predicted[mask],
            zero_division=0
        ),

        "f1": f1_score(
            y_test[mask],
            predicted[mask],
            zero_division=0
        ),

        "accuracy": accuracy_score(
            y_test[mask],
            predicted[mask]
        )
    })


pd.DataFrame(source_results).to_csv(
    RESULTS / "experiment_1_hybrid_v2_sources.csv",
    index=False
)


print("\n" + "=" * 65)
print("FINAL HYBRID V2 RESULTS")
print("=" * 65)

for key, value in result.items():

    print(key, ":", value)

print("\nRESULTS BY SOURCE")

print(
    pd.DataFrame(source_results)
    .round(4)
    .to_string(index=False)
)

print("\nOriginal Hybrid F1: 0.5076")

print("Supervised MiniLM SVM F1: 0.7245")

print("\nEXPERIMENT 1 HYBRID V2 COMPLETE")
