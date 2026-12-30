import hashlib
import json
import subprocess

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from backend.app.ml.config import (
    ROOT_DIR,
    TRAIN_PATH,
    TEST_PATH,
    PREPROCESSOR_PATH,
    TARGET_COLUMN,
    RANDOM_STATE,
    CV_FOLDS,
)

from backend.app.ml.evaluation import evaluate_model

from backend.app.ml.algorithms.threshold_classifier import (
    ThresholdClassifier,
)


OUTPUT_DIR = ROOT_DIR / "artifacts" / "ct"
THRESHOLD = 0.45


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(columns=[TARGET_COLUMN])
    y_train = train[TARGET_COLUMN]

    X_test = test.drop(columns=[TARGET_COLUMN])
    y_test = test[TARGET_COLUMN]

    # 2. Load preprocessing template
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # 3. Configure selected algorithm
    estimator = LogisticRegression(
        C=1,
        penalty="l1",
        solver="liblinear",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    model = ThresholdClassifier(
        estimator=estimator,
        threshold=THRESHOLD,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    # 4. Cross-validation
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train), start=1
    ):
        fold_pipeline = clone(pipeline)

        fold_pipeline.fit(
            X_train.iloc[train_idx],
            y_train.iloc[train_idx],
        )

        predictions = fold_pipeline.predict(
            X_train.iloc[val_idx]
        )

        probabilities = fold_pipeline.predict_proba(
            X_train.iloc[val_idx]
        )[:, 1]

        metrics = evaluate_model(
            y_train.iloc[val_idx],
            predictions,
            probabilities,
        )

        fold_results.append(metrics)

        print(f"Fold {fold}: {metrics}")

    # 5. Aggregate cross-validation metrics
    cv_metrics = {}

    for name in fold_results[0]:
        values = [
            result[name] for result in fold_results
        ]

        cv_metrics[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    # 6. Train candidate on complete training set
    pipeline.fit(X_train, y_train)

    # 7. Evaluate candidate on held-out test set
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    test_metrics = evaluate_model(
        y_test,
        predictions,
        probabilities,
    )

    # 8. Save candidate separately
    candidate_path = OUTPUT_DIR / "cardio_model_candidate.joblib"

    joblib.dump(pipeline, candidate_path)

    # 9. Save metrics and traceability
    report = {
        "model": "Logistic Regression",
        "status": "candidate",
        "threshold": THRESHOLD,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "parameters": estimator.get_params(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT_DIR,
            text=True,
        ).strip(),
        "train_data_sha256": file_hash(TRAIN_PATH),
        "dvc_lock_sha256": file_hash(
            ROOT_DIR / "dvc.lock"
        ),
        "candidate_sha256": file_hash(candidate_path),
        "cross_validation": cv_metrics,
        "test_metrics": {
            name: float(value)
            for name, value in test_metrics.items()
        },
    }

    metrics_path = OUTPUT_DIR / "metrics.json"

    metrics_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=4))

    print("\nContinuous Training completed")
    print(f"Candidate saved: {candidate_path}")
    print(f"Metrics saved: {metrics_path}")
    print("Production model remains unchanged")


if __name__ == "__main__":
    main()