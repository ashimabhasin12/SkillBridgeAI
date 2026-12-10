
import json
import time
import hashlib

import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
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


# 1. Load annotated SkillSpan data

def load_dataset(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required dataset missing: {path}"
        )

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

    samples = []

    for index, record in enumerate(records):

        text = " ".join(record["tokens"])

        annotations = (
            record["tags_skill"]
            + record["tags_knowledge"]
        )

        actual = int(
            any(tag != "O" for tag in annotations)
        )

        normalized = " ".join(
            text.casefold().split()
        )

        fingerprint = hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

        samples.append({
            "record_id": record.get("idx", index),
            "source": record.get("source", ""),
            "text": text,
            "actual": actual,
            "fingerprint": fingerprint
        })

    return pd.DataFrame(samples)


print("=" * 65)
print("EXPERIMENT 1 V2 - SUPERVISED SKILL DETECTION")
print("=" * 65)


train = load_dataset(DATA / "train.json")

test = load_dataset(DATA / "test.json")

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


# 2. Prevent exact sentence leakage

test_keys = set(test["fingerprint"])

removed_train = int(
    train["fingerprint"].isin(test_keys).sum()
)

train = train[
    ~train["fingerprint"].isin(test_keys)
].copy()

train = train.drop_duplicates(
    subset=["fingerprint"]
)


if dev_path:

    validation = load_dataset(dev_path)

    validation = validation[
        ~validation["fingerprint"].isin(test_keys)
    ].copy()

    validation = validation.drop_duplicates(
        subset=["fingerprint"]
    )

    train = train[
        ~train["fingerprint"].isin(
            validation["fingerprint"]
        )
    ].copy()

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


print("\nDATASET STATISTICS")

print("Training samples:", len(train))

print("Validation samples:", len(validation))

print("Test samples:", len(test))

print(
    "Training/test overlaps removed:",
    removed_train
)

print("Exact sentence leakage checks: PASSED")


X_train = train["text"].tolist()
y_train = train["actual"].to_numpy()

X_val = validation["text"].tolist()
y_val = validation["actual"].to_numpy()

X_test = test["text"].tolist()
y_test = test["actual"].to_numpy()


# 3. Define supervised models

models = {

    "TF-IDF Logistic Regression": Pipeline([

        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=50000,
            sublinear_tf=True
        )),

        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED
        ))
    ]),

    "TF-IDF Linear SVM": Pipeline([

        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=50000,
            sublinear_tf=True
        )),

        ("classifier", LinearSVC(
            class_weight="balanced",
            random_state=SEED,
            max_iter=10000
        ))
    ]),

    "Character TF-IDF Linear SVM": Pipeline([

        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=80000,
            sublinear_tf=True
        )),

        ("classifier", LinearSVC(
            class_weight="balanced",
            random_state=SEED,
            max_iter=10000
        ))
    ])
}


# 4. Select thresholds using validation data only

def select_threshold(scores, actual):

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
            actual,
            predicted,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_f1


# 5. Train and evaluate

results = []
predictions = []


for name, model in models.items():

    print("\n" + "-" * 65)
    print("TRAINING:", name)

    started = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - started

    val_scores = model.decision_function(X_val)

    threshold, validation_f1 = select_threshold(
        val_scores, y_val
    )

    started = time.perf_counter()

    test_scores = model.decision_function(X_test)

    predicted = (
        test_scores >= threshold
    ).astype(int)

    inference_time = (
        time.perf_counter() - started
    )

    precision = precision_score(
        y_test, predicted,
        zero_division=0
    )

    recall = recall_score(
        y_test, predicted,
        zero_division=0
    )

    f1 = f1_score(
        y_test, predicted,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_test, predicted
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predicted,
        labels=[0, 1]
    ).ravel()

    result = {
        "model_name": name,
        "training_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "validation_f1": round(validation_f1, 4),
        "selected_threshold": threshold,
        "precision_score": round(precision, 4),
        "recall_score": round(recall, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "training_seconds": round(training_time, 4),
        "inference_seconds": round(inference_time, 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn)
    }

    results.append(result)

    for index, row in enumerate(
        test.itertuples(index=False)
    ):

        predictions.append({
            "model": name,
            "record_id": row.record_id,
            "source": row.source,
            "text": row.text,
            "actual": int(row.actual),
            "predicted": int(predicted[index]),
            "decision_score": float(test_scores[index])
        })

    print("Validation F1:", round(validation_f1, 4))
    print("Test precision:", round(precision, 4))
    print("Test recall:", round(recall, 4))
    print("Test F1:", round(f1, 4))
    print("Test accuracy:", round(accuracy, 4))


# 6. Preserve the original experiment

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS / "experiment_1_v2_results.csv",
    index=False
)

pd.DataFrame(predictions).to_csv(
    RESULTS / "experiment_1_v2_predictions.csv",
    index=False
)


print("\n" + "=" * 65)
print("FINAL SUPERVISED MODEL COMPARISON")
print("=" * 65)

print(
    results_df[[
        "model_name",
        "validation_f1",
        "precision_score",
        "recall_score",
        "f1_score",
        "accuracy"
    ]].to_string(index=False)
)

print("\nOriginal hybrid F1: 0.5076")

print("\nResults saved to:", RESULTS)

print("EXPERIMENT 1 V2 COMPLETE")
