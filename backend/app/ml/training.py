import hashlib
import subprocess

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from backend.app.ml.config import (
    ROOT_DIR,
    TRAIN_PATH,
    PREPROCESSOR_PATH,
    TARGET_COLUMN,
    RANDOM_STATE,
    CV_FOLDS,
    PRIMARY_METRIC,
)

from backend.app.ml.mlflow_config import setup_mlflow
from backend.app.ml.evaluation import evaluate_model


# Git traceability
def get_git_info():

    def git_command(*args):
        return subprocess.check_output(
            ["git", *args],
            cwd=ROOT_DIR,
            text=True,
        ).strip()

    return {
        "git_commit": git_command("rev-parse", "HEAD"),
        "git_branch": git_command("branch", "--show-current"),
        "git_dirty": str(
            bool(git_command("status", "--porcelain"))
        ),
    }


# File traceability
def get_file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Confusion matrix logging
def log_confusion_matrix(y_true, y_pred, name):

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(5, 4))

    try:
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["No disease", "Disease"],
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
        )

        ax.set_title(name)
        fig.tight_layout()

        mlflow.log_figure(
            fig,
            f"confusion_matrices/{name}.png",
        )

    finally:
        plt.close(fig)


# Common training pipeline
def train_model(model, model_name, author):

    # 1. Configure MLflow
    setup_mlflow()

    # 2. Load training data
    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # 3. Load preprocessing template
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    # 4. Configure cross-validation
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_results = []

    all_y_true = []
    all_y_pred = []

    # 5. Start MLflow run
    with mlflow.start_run(
        run_name=f"{author}-{model_name}"
    ) as run:

        # Experiment tags
        mlflow.set_tags({
            "author": author,
            "model_name": model_name,
            "dataset": "Cleveland",
            "primary_metric": PRIMARY_METRIC,
        })

        # Git and DVC traceability
        mlflow.set_tags(get_git_info())

        mlflow.log_params({
            "train_data_sha256": get_file_hash(
                TRAIN_PATH
            ),
            "preprocessor_sha256": get_file_hash(
                PREPROCESSOR_PATH
            ),
            "dvc_lock_sha256": get_file_hash(
                ROOT_DIR / "dvc.lock"
            ),
        })

        mlflow.log_artifact(
            str(ROOT_DIR / "dvc.lock"),
            artifact_path="reproducibility",
        )

        # Training configuration
        mlflow.log_params({
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "train_size": len(X),
        })

        # Model hyperparameters
        mlflow.log_params({
            f"model__{key}": value
            for key, value in model.get_params().items()
        })

        # 6. Cross-validation
        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X, y), start=1
        ):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            # Independent pipeline for each fold
            fold_pipeline = clone(pipeline)

            fold_pipeline.fit(X_train, y_train)

            # Predictions
            y_pred = fold_pipeline.predict(X_val)

            # Scores for ROC-AUC
            if hasattr(fold_pipeline, "predict_proba"):
                y_score = fold_pipeline.predict_proba(
                    X_val
                )[:, 1]
            else:
                y_score = fold_pipeline.decision_function(
                    X_val
                )

            # Evaluate fold
            metrics = evaluate_model(
                y_val, y_pred, y_score
            )

            fold_results.append(metrics)

            # Collect out-of-fold predictions
            all_y_true.extend(y_val.tolist())
            all_y_pred.extend(y_pred.tolist())

            # Log fold confusion matrix
            log_confusion_matrix(
                y_val,
                y_pred,
                f"fold_{fold}",
            )

            # Log fold metrics
            for name, value in metrics.items():
                mlflow.log_metric(
                    f"fold_{name}",
                    float(value),
                    step=fold,
                )

            print(f"Fold {fold}: {metrics}")

        # 7. Aggregate metrics
        results = {}

        for name in fold_results[0]:

            values = [
                result[name] for result in fold_results
            ]

            results[f"cv_{name}_mean"] = float(
                np.mean(values)
            )

            results[f"cv_{name}_std"] = float(
                np.std(values)
            )

        mlflow.log_metrics(results)

        # 8. Global cross-validation confusion matrix
        log_confusion_matrix(
            all_y_true,
            all_y_pred,
            "global_cv",
        )

        # 9. Train on all training data
        pipeline.fit(X, y)

        # 10. Define model signature
        input_example = X.head(5).copy()

        signature = infer_signature(
            input_example,
            pipeline.predict(input_example),
        )

        # 11. Save complete pipeline
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
        )

        # 12. Display results
        print("\nCross-validation results:")

        for name, value in results.items():
            print(f"{name}: {value:.4f}")

        print(f"\nRun ID: {run.info.run_id}")
        print(f"Model URI: {model_info.model_uri}")

        return results