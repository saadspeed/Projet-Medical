"""Bilal: K-Nearest Neighbors (KNN) integration for CardioAI.

Follows Saad's shared ML architecture strictly:
- Uses only the 242 training observations (cleveland_train.csv); never accesses the 61 final test rows.
- Clones and fits the shared unfitted ColumnTransformer preprocessor (median imputation + StandardScaler
  for numeric variables; most_frequent imputation + OneHotEncoder for categorical variables) inside each CV fold.
- Evaluates 5-fold StratifiedKFold (shuffle=True, random_state=42) across all 6 project metrics.
- Supports offline local execution (--local --output <dir>), single/baseline runs, full 28-grid sweep (--all),
  and idempotent Databricks MLflow tracking via backend.app.ml.training.train_model.
"""

import argparse
from contextlib import contextmanager
import functools
import hashlib
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.app.ml.config import (
    CV_FOLDS,
    PREPROCESSOR_PATH,
    PRIMARY_METRIC,
    RANDOM_STATE,
    ROOT_DIR,
    TARGET_COLUMN,
    TRAIN_PATH,
)
from backend.app.ml.evaluation import evaluate_model

AUTHOR = "Bilal"
NEIGHBORS = (3, 5, 7, 9, 11, 15, 21)
WEIGHTS = ("uniform", "distance")
METRICS = ("euclidean", "manhattan")
BASELINE = (5, "uniform", "euclidean")

EXPECTED_TRAIN_ROWS = 242
EXPECTED_FEATURE_COLS = 13


def configurations():
    """Return the 28 hyperparameter combinations (7 x 2 x 2)."""
    return list(itertools.product(NEIGHBORS, WEIGHTS, METRICS))


def build_model(params):
    """Instantiate KNeighborsClassifier for (n_neighbors, weights, metric)."""
    n_neighbors, weights, metric = params
    return KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        metric=metric,
    )


def run_name(params):
    """Return standardized model run identifier matching CardioAI conventions."""
    n_neighbors, weights, metric = params
    return f"KNN-k{n_neighbors}-{weights}-{metric}"


def rank_rows(rows):
    """Rank configurations by mean ROC-AUC (desc), mean Recall (desc), ROC-AUC std (asc)."""
    return sorted(
        rows,
        key=lambda r: (
            -r["cv_roc_auc_mean"],
            -r["cv_recall_mean"],
            r["cv_roc_auc_std"],
            r["configuration"],
        ),
    )


def verify_preprocessor(preprocessor):
    """Verify the shared preprocessor matches the expected leakage-free structure."""
    if not isinstance(preprocessor, ColumnTransformer):
        raise TypeError("Expected shared preprocessor to be a ColumnTransformer")

    transformers = {name: trans for name, trans, _ in preprocessor.transformers}
    if "numeric" not in transformers or "categorical" not in transformers:
        raise ValueError("Preprocessor must contain 'numeric' and 'categorical' branches")

    num_steps = dict(transformers["numeric"].steps)
    cat_steps = dict(transformers["categorical"].steps)

    if not isinstance(num_steps.get("imputer"), SimpleImputer) or not isinstance(
        num_steps.get("scaler"), StandardScaler
    ):
        raise ValueError("Numeric pipeline must include SimpleImputer and StandardScaler")

    if not isinstance(cat_steps.get("imputer"), SimpleImputer) or not isinstance(
        cat_steps.get("encoder"), OneHotEncoder
    ):
        raise ValueError("Categorical pipeline must include SimpleImputer and OneHotEncoder")


def load_train():
    """Load strictly the 242 training observations and the unfitted preprocessor template."""
    df = pd.read_csv(TRAIN_PATH)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    if X.shape != (EXPECTED_TRAIN_ROWS, EXPECTED_FEATURE_COLS):
        raise ValueError(
            f"Unexpected training dimensions {X.shape}; expected "
            f"({EXPECTED_TRAIN_ROWS}, {EXPECTED_FEATURE_COLS})"
        )
    if set(y.unique()) != {0, 1}:
        raise ValueError("Expected binary target column with values {0, 1}")

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    verify_preprocessor(preprocessor)
    return X, y, preprocessor


def build_pipeline(params, preprocessor):
    """Construct an unfitted sklearn Pipeline combining preprocessor and KNN."""
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", build_model(params)),
    ])


def offline_cv(params, X, y, preprocessor):
    """Execute 5-fold StratifiedKFold identical to backend.app.ml.training.train_model."""
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    pipeline = build_pipeline(params, preprocessor)

    metrics_by_fold = []
    matrices = []
    validation_indices = []

    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Fit preprocessing + KNN strictly on fold training split (no data leakage)
        fold_pipeline = clone(pipeline)
        fold_pipeline.fit(X_train, y_train)

        y_pred = fold_pipeline.predict(X_val)
        y_score = fold_pipeline.predict_proba(X_val)[:, 1]

        metrics_by_fold.append(evaluate_model(y_val, y_pred, y_score))
        matrices.append(confusion_matrix(y_val, y_pred, labels=[0, 1]))
        validation_indices.extend(val_idx.tolist())

    if sorted(validation_indices) != list(range(len(X))):
        raise RuntimeError("Cross-validation folds do not form an exact partition of training data")

    result = {
        "configuration": run_name(params),
        "n_neighbors": params[0],
        "weights": params[1],
        "metric": params[2],
    }

    for metric_name in metrics_by_fold[0]:
        values = [fold[metric_name] for fold in metrics_by_fold]
        result[f"cv_{metric_name}_mean"] = float(np.mean(values))
        result[f"cv_{metric_name}_std"] = float(np.std(values))

    global_cm = np.sum(matrices, axis=0)
    tn, fp, fn, tp = (int(v) for v in global_cm.ravel())

    result["tn"] = tn
    result["fp"] = fp
    result["fn"] = fn
    result["tp"] = tp
    result["fold_metrics"] = metrics_by_fold
    result["fold_confusion_matrices"] = [m.tolist() for m in matrices]
    result["global_confusion_matrix"] = global_cm.tolist()
    return result


def file_sha256(path):
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_saved_pipeline(pipeline, artifact_path, X_train_sample):
    """Verify save/reload, predict, predict_proba, reproducibility, and synthetic input compatibility."""
    restored = joblib.load(artifact_path)

    pred_orig = pipeline.predict(X_train_sample)
    pred_rest = restored.predict(X_train_sample)
    proba_orig = pipeline.predict_proba(X_train_sample)
    proba_rest = restored.predict_proba(X_train_sample)

    np.testing.assert_array_equal(pred_orig, pred_rest)
    np.testing.assert_allclose(proba_orig, proba_rest, rtol=0.0, atol=1e-12)

    # Synthetic input test (never touching final test data)
    synthetic = pd.DataFrame([
        {
            "age": 54.0,
            "sex": 1.0,
            "cp": 4.0,
            "trestbps": 130.0,
            "chol": 245.0,
            "fbs": 0.0,
            "restecg": 0.0,
            "thalach": 150.0,
            "exang": 0.0,
            "oldpeak": 1.0,
            "slope": 2.0,
            "ca": 0.0,
            "thal": 3.0,
        },
        {
            "age": 62.0,
            "sex": 0.0,
            "cp": 3.0,
            "trestbps": 140.0,
            "chol": 268.0,
            "fbs": 0.0,
            "restecg": 2.0,
            "thalach": 160.0,
            "exang": 0.0,
            "oldpeak": 0.6,
            "slope": 2.0,
            "ca": np.nan,
            "thal": np.nan,
        },
    ])[list(X_train_sample.columns)]

    syn_pred = restored.predict(synthetic)
    syn_proba = restored.predict_proba(synthetic)

    if syn_pred.shape != (2,) or syn_proba.shape != (2, 2):
        raise RuntimeError("Synthetic prediction output shape mismatch")
    if not np.allclose(syn_proba.sum(axis=1), 1.0):
        raise RuntimeError("Predicted probabilities do not sum to 1.0")
    if not set(syn_pred.tolist()).issubset({0, 1}):
        raise RuntimeError("Predicted classes outside {0, 1}")

    return {
        "train_sample_predictions_identical": True,
        "train_sample_probabilities_identical": True,
        "synthetic_missing_values_handled": True,
        "synthetic_predictions": syn_pred.tolist(),
        "synthetic_probabilities": syn_proba.tolist(),
    }


def local_sweep(params_list, output):
    """Run offline cross-validation, save CSV/JSON tables, and persist/verify best fitted pipeline."""
    X, y, template = load_train()
    evaluated = [offline_cv(p, X, y, template) for p in params_list]
    rows = rank_rows(evaluated)
    best = rows[0]

    best_params = (best["n_neighbors"], best["weights"], best["metric"])
    best_pipeline = build_pipeline(best_params, template)
    best_pipeline.fit(X, y)

    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "best_knn.joblib"
    joblib.dump(best_pipeline, artifact)

    validation_checks = verify_saved_pipeline(best_pipeline, artifact, X.head(10))

    best_summary = {
        "author": AUTHOR,
        "model_family": "KNeighborsClassifier",
        "primary_metric": PRIMARY_METRIC,
        "configuration": best["configuration"],
        "hyperparameters": {
            "n_neighbors": best["n_neighbors"],
            "weights": best["weights"],
            "metric": best["metric"],
        },
        "cv_metrics": {
            "roc_auc_mean": best["cv_roc_auc_mean"],
            "roc_auc_std": best["cv_roc_auc_std"],
            "accuracy_mean": best["cv_accuracy_mean"],
            "accuracy_std": best["cv_accuracy_std"],
            "precision_mean": best["cv_precision_mean"],
            "precision_std": best["cv_precision_std"],
            "recall_mean": best["cv_recall_mean"],
            "recall_std": best["cv_recall_std"],
            "f1_mean": best["cv_f1_mean"],
            "f1_std": best["cv_f1_std"],
            "specificity_mean": best["cv_specificity_mean"],
            "specificity_std": best["cv_specificity_std"],
        },
        "global_confusion_matrix": best["global_confusion_matrix"],
        "confusion_counts": {
            "tn": best["tn"],
            "fp": best["fp"],
            "fn": best["fn"],
            "tp": best["tp"],
        },
    }

    details = {
        "mode": "local_cv_no_mlflow",
        "author": AUTHOR,
        "train_size": len(X),
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "configurations_tested": len(rows),
        "total_cv_fits": len(rows) * CV_FOLDS,
        "final_test_used": False,
        "train_sha256": file_sha256(TRAIN_PATH),
        "preprocessor_sha256": file_sha256(PREPROCESSOR_PATH),
        "dvc_lock_sha256": file_sha256(ROOT_DIR / "dvc.lock"),
        "model_sha256": file_sha256(artifact),
        "reload_verified": True,
        "technical_checks": validation_checks,
        "best_model": best_summary,
        "results": rows,
    }

    (output / "results.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )
    (output / "best_knn_params.json").write_text(
        json.dumps(best_summary, indent=2),
        encoding="utf-8",
    )

    flat_rows = [
        {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
        for r in rows
    ]
    df_csv = pd.DataFrame(flat_rows)
    df_csv.to_csv(output / "results.csv", index=False)
    df_csv.to_csv(output / "knn_results.csv", index=False)

    print(f"Local CV complete: {len(rows)} configuration(s) ({len(rows) * CV_FOLDS} fold fits).")
    print(f"Best configuration: {best['configuration']}")
    print(
        f"ROC-AUC: {best['cv_roc_auc_mean']:.6f} +/- {best['cv_roc_auc_std']:.6f} | "
        f"Accuracy: {best['cv_accuracy_mean']:.6f} | "
        f"Recall: {best['cv_recall_mean']:.6f} | "
        f"Specificity: {best['cv_specificity_mean']:.6f}"
    )
    return rows


@contextmanager
def _safe_non_databricks_skops_compat():
    """Allow numpy.dtype ONLY when running against a non-Databricks local tracking URI.

    When MLFLOW_TRACKING_URI == 'databricks', MLflow 3.18.2 natively selects cloudpickle,
    so Saad's training.py runs completely untouched without any wrapper intervention.
    """
    import mlflow
    import mlflow.sklearn
    from mlflow.utils.uri import is_databricks_uri

    if is_databricks_uri(mlflow.get_tracking_uri()):
        yield
        return

    orig_log_model = mlflow.sklearn.log_model

    @functools.wraps(orig_log_model)
    def _compat_log_model(*args, **kwargs):
        if kwargs.get("skops_trusted_types") is None and kwargs.get("serialization_format") in (None, "skops"):
            kwargs["skops_trusted_types"] = ["numpy.dtype"]
        return orig_log_model(*args, **kwargs)

    mlflow.sklearn.log_model = _compat_log_model
    try:
        yield
    finally:
        mlflow.sklearn.log_model = orig_log_model


def _find_existing_finished_run(client, experiment_id, model_label):
    """Find an already completed Bilal run for model_label to prevent duplicates on resume."""
    filter_str = (
        f"tags.author = '{AUTHOR}' and "
        f"tags.model_name = '{model_label}' and "
        f"attributes.status = 'FINISHED'"
    )
    runs = client.search_runs(
        experiment_ids=[str(experiment_id)],
        filter_string=filter_str,
        order_by=["attributes.start_time DESC"],
        max_results=5,
    )
    required_metrics = {
        "cv_accuracy_mean",
        "cv_accuracy_std",
        "cv_precision_mean",
        "cv_precision_std",
        "cv_recall_mean",
        "cv_recall_std",
        "cv_f1_mean",
        "cv_f1_std",
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
        "cv_specificity_mean",
        "cv_specificity_std",
    }
    for candidate in runs:
        if not required_metrics.issubset(set(candidate.data.metrics.keys())):
            continue
        outputs = candidate.outputs.model_outputs if candidate.outputs else []
        if outputs:
            return candidate, f"models:/{outputs[0].model_id}"
        return candidate, f"runs:/{candidate.info.run_id}/model"
    return None, None


def remote_sweep(params_list, output=None, force_rerun=False):
    """Log configurations to MLflow (Databricks) via Saad's shared train_model pipeline."""
    import mlflow
    from backend.app.ml.mlflow_config import setup_mlflow
    from backend.app.ml.training import train_model

    experiment = setup_mlflow()
    client = mlflow.tracking.MlflowClient()
    X, _, _ = load_train()

    rows = []
    with _safe_non_databricks_skops_compat():
        for idx, params in enumerate(params_list, start=1):
            label = run_name(params)

            if not force_rerun:
                existing_run, existing_uri = _find_existing_finished_run(
                    client, experiment.experiment_id, label
                )
                if existing_run is not None:
                    print(
                        f"[{idx}/{len(params_list)}] Skipping existing FINISHED run "
                        f"{label} (run_id={existing_run.info.run_id})"
                    )
                    metrics_subset = {
                        k: float(v)
                        for k, v in existing_run.data.metrics.items()
                        if k.startswith("cv_")
                    }
                    rows.append({
                        "configuration": label,
                        "n_neighbors": params[0],
                        "weights": params[1],
                        "metric": params[2],
                        "run_id": existing_run.info.run_id,
                        "model_uri": existing_uri,
                        "reused_existing": True,
                        **metrics_subset,
                    })
                    continue

            print(f"[{idx}/{len(params_list)}] Training and logging {AUTHOR}-{label} ...")
            scores = train_model(
                model=build_model(params),
                model_name=label,
                author=AUTHOR,
            )
            active = mlflow.last_active_run()
            if active is None:
                raise RuntimeError("MLflow did not return a completed run")

            saved = client.get_run(active.info.run_id)
            if (
                saved.info.status != "FINISHED"
                or saved.info.experiment_id != str(experiment.experiment_id)
            ):
                raise RuntimeError("Unexpected MLflow run status or experiment ID")

            cm_files = {
                a.path for a in client.list_artifacts(active.info.run_id, "confusion_matrices")
            }
            expected_cm = {
                f"confusion_matrices/fold_{i}.png" for i in range(1, CV_FOLDS + 1)
            } | {"confusion_matrices/global_cv.png"}
            if not expected_cm.issubset(cm_files):
                raise RuntimeError(f"Missing confusion matrix artifacts for {label}")

            for m_name, m_val in scores.items():
                if m_name not in saved.data.metrics or not np.isclose(
                    saved.data.metrics[m_name], m_val
                ):
                    raise RuntimeError(f"Missing or inconsistent metric in MLflow: {m_name}")

            outputs = saved.outputs.model_outputs if saved.outputs else []
            if outputs:
                model_uri = f"models:/{outputs[0].model_id}"
            else:
                model_uri = f"runs:/{active.info.run_id}/model"

            # Smoke-test reload strictly on training rows (never on the 61 test rows)
            reloaded = mlflow.sklearn.load_model(model_uri)
            if reloaded.predict(X.head(5)).shape != (5,):
                raise RuntimeError("Reloaded MLflow model failed smoke check")

            rows.append({
                "configuration": label,
                "n_neighbors": params[0],
                "weights": params[1],
                "metric": params[2],
                "run_id": active.info.run_id,
                "model_uri": model_uri,
                "reused_existing": False,
                **scores,
            })

    ranked = rank_rows(rows)
    print("\n=== Ranked MLflow Runs ===")
    for rank_idx, row in enumerate(ranked, start=1):
        print(
            f"#{rank_idx:02d} {row['configuration']} | "
            f"ROC-AUC={row['cv_roc_auc_mean']:.6f} | "
            f"run_id={row['run_id']} | model_uri={row['model_uri']}"
        )

    if output is not None:
        if output.resolve().is_relative_to(ROOT_DIR.resolve()):
            raise ValueError("Output directory must be outside the repository")
        output.mkdir(parents=True, exist_ok=True)
        (output / "mlflow_runs.json").write_text(
            json.dumps(
                {
                    "experiment_id": str(experiment.experiment_id),
                    "experiment_name": experiment.name,
                    "total_runs": len(ranked),
                    "best_run": ranked[0] if ranked else None,
                    "runs": ranked,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        pd.DataFrame(ranked).to_csv(output / "mlflow_runs.csv", index=False)

    return ranked


def validate_output_outside_repo(parser, output_path):
    """Ensure local artifacts containing fitted KNN training rows stay outside Git repo."""
    if output_path is None:
        parser.error("--local requires --output pointing to a folder outside the repository")
    if output_path.resolve().is_relative_to(ROOT_DIR.resolve()):
        parser.error("Output artifacts must be written outside the repository")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all 28 KNN hyperparameter configurations (7 x 2 x 2)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run offline cross-validation and save best pipeline without MLflow connection",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Directory outside the repository for local results/models or remote run summary",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        choices=NEIGHBORS,
        default=BASELINE[0],
        help="Number of neighbors K for single-configuration run (default: 5)",
    )
    parser.add_argument(
        "--weights",
        choices=WEIGHTS,
        default=BASELINE[1],
        help="Neighbor weighting scheme for single-configuration run (default: uniform)",
    )
    parser.add_argument(
        "--metric",
        choices=METRICS,
        default=BASELINE[2],
        help="Distance metric for single-configuration run (default: euclidean)",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Re-execute remote MLflow runs even if an identical FINISHED run already exists",
    )
    args = parser.parse_args()

    params_list = (
        configurations()
        if args.all
        else [(args.neighbors, args.weights, args.metric)]
    )

    if args.local:
        validate_output_outside_repo(parser, args.output)
        local_sweep(params_list, args.output)
    else:
        if args.output is not None and args.output.resolve().is_relative_to(ROOT_DIR.resolve()):
            parser.error("Output artifacts must be written outside the repository")
        remote_sweep(params_list, output=args.output, force_rerun=args.force_rerun)


if __name__ == "__main__":
    main()
