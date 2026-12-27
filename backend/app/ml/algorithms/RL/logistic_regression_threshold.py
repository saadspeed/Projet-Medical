
import joblib
import mlflow
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix

from backend.app.ml.config import (
    TRAIN_PATH,
    PREPROCESSOR_PATH,
    TARGET_COLUMN,
    RANDOM_STATE,
    CV_FOLDS,
)

from backend.app.ml.mlflow_config import setup_mlflow
from backend.app.ml.evaluation import evaluate_model
from backend.app.ml.training import log_confusion_matrix


THRESHOLDS = [0.50, 0.45, 0.40, 0.35, 0.30]


def main():
    setup_mlflow()

    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    model = LogisticRegression(
        C=1,
        penalty="l1",
        solver="liblinear",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Out-of-fold probabilities
    probabilities = np.zeros(len(X))

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):
        fold_pipeline = clone(pipeline)

        fold_pipeline.fit(
            X.iloc[train_idx],
            y.iloc[train_idx],
        )

        probabilities[val_idx] = (
            fold_pipeline.predict_proba(
                X.iloc[val_idx]
            )[:, 1]
        )

        print(f"Fold {fold} completed")

    results = []

    # Compare decision thresholds
    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = evaluate_model(
            y, predictions, probabilities
        )

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        row = {
            "threshold": threshold,
            **metrics,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        }

        results.append(row)

        with mlflow.start_run(
            run_name=f"Saad-LR-Threshold-{threshold:.2f}"
        ):
            mlflow.set_tags({
                "author": "Saad",
                "model_name": "LogisticRegression",
                "experiment_type": "threshold_analysis",
                "dataset": "Cleveland",
            })

            mlflow.log_params({
                "threshold": threshold,
                "model__C": 1,
                "model__penalty": "l1",
                "model__solver": "liblinear",
                "random_state": RANDOM_STATE,
                "cv_folds": CV_FOLDS,
                "train_size": len(X),
            })

            mlflow.log_metrics({
                f"oof_{key}": float(value)
                for key, value in metrics.items()
            })

            mlflow.log_metrics({
                "TN": float(tn),
                "FP": float(fp),
                "FN": float(fn),
                "TP": float(tp),
            })

            log_confusion_matrix(
                y,
                predictions,
                "global_cv",
            )

    results_df = pd.DataFrame(results)

    print("\nThreshold comparison:")
    print(results_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
