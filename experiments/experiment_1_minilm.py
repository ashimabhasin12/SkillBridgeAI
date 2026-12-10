
import json
import time
import hashlib

import numpy as np
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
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
            "text": text,
            "source": record.get("source", ""),
            "actual": int(
                any(tag != "O" for tag in tags)
            ),
            "fingerprint": fingerprint
        })

    return pd.DataFrame(rows)


print("=" * 65)
print("EXPERIMENT 1 - SUPERVISED MINILM")
print("=" * 65)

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

print("\nLoading MiniLM transformer...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


def encode_dataset(name, data):

    print("\nEncoding:", name)

    started = time.perf_counter()

    embeddings = model.encode(
        data["text"].tolist(),
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    elapsed = time.perf_counter() - started

    print("Encoding seconds:", elapsed)

    return embeddings, elapsed


X_train, train_encoding = encode_dataset(
    "Training", train
)

X_val, val_encoding = encode_dataset(
    "Validation", validation
)

y_train = train["actual"].to_numpy()
y_val = validation["actual"].to_numpy()

models = {
    "MiniLM Logistic Regression":
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=SEED
        ),

    "MiniLM Linear SVM":
        LinearSVC(
            class_weight="balanced",
            max_iter=10000,
            random_state=SEED
        )
}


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

        predictions = (
            scores >= threshold
        ).astype(int)

        score = f1_score(
            labels,
            predictions,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score

            best_threshold = float(threshold)

    return best_threshold, best_f1


# Train and freeze settings before test evaluation.

trained = []

for name, classifier in models.items():

    started = time.perf_counter()

    classifier.fit(X_train, y_train)

    training_seconds = (
        time.perf_counter() - started
    )

    validation_scores = (
        classifier.decision_function(X_val)
    )

    threshold, validation_f1 = select_threshold(
        validation_scores, y_val
    )

    trained.append((
        name,
        classifier,
        threshold,
        validation_f1,
        training_seconds
    ))

    print("\nModel:", name)
    print("Validation F1:", validation_f1)
    print("Selected threshold:", threshold)


X_test, test_encoding = encode_dataset(
    "Test", test
)

y_test = test["actual"].to_numpy()

results = []
predictions = []
source_results = []


for (
    name,
    classifier,
    threshold,
    validation_f1,
    training_seconds
) in trained:

    started = time.perf_counter()

    scores = classifier.decision_function(
        X_test
    )

    predicted = (
        scores >= threshold
    ).astype(int)

    inference_seconds = (
        time.perf_counter() - started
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
        "validation_f1": validation_f1,
        "selected_threshold": threshold,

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

        "training_seconds": training_seconds,
        "train_encoding_seconds": train_encoding,
        "validation_encoding_seconds": val_encoding,
        "test_encoding_seconds": test_encoding,
        "classifier_inference_seconds":
            inference_seconds
    }

    results.append(result)

    for i, row in enumerate(
        test.itertuples(index=False)
    ):

        predictions.append({
            "model": name,
            "record_id": row.record_id,
            "source": row.source,
            "text": row.text,
            "actual": int(row.actual),
            "predicted": int(predicted[i]),
            "decision_score": float(scores[i])
        })

    # Evaluate each dataset source separately.

    for source in test["source"].unique():

        mask = (
            test["source"].to_numpy() == source
        )

        source_results.append({
            "model": name,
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
            )
        })


df = pd.DataFrame(results)

df.to_csv(
    RESULTS / "experiment_1_minilm_results.csv",
    index=False
)

pd.DataFrame(predictions).to_csv(
    RESULTS / "experiment_1_minilm_predictions.csv",
    index=False
)

pd.DataFrame(source_results).to_csv(
    RESULTS / "experiment_1_minilm_sources.csv",
    index=False
)

print("\nFINAL MINILM RESULTS")

print(df[[
    "model_name",
    "validation_f1",
    "precision_score",
    "recall_score",
    "f1_score",
    "accuracy"
]].round(4).to_string(index=False))

print("\nRESULTS BY DATASET SOURCE")

print(
    pd.DataFrame(source_results)
    .round(4)
    .to_string(index=False)
)

print("\nEXPERIMENT 1 MINILM COMPLETE")
