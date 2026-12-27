"""Yassir: Gradient Boosting experiments for CardioAI.

Cross-validation, metrics and MLflow logging are handled by the shared
train_model(). This module only defines the configurations and launches them.

    python -m backend.app.ml.algorithms.gradient_boosting --list
    python -m backend.app.ml.algorithms.gradient_boosting --config GB01
    python -m backend.app.ml.algorithms.gradient_boosting --all
"""

import argparse
import itertools
import subprocess

import mlflow
from sklearn.ensemble import GradientBoostingClassifier

from backend.app.ml.config import (
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    ROOT_DIR,
    TRAIN_PATH,
)
from backend.app.ml.mlflow_config import setup_mlflow
from backend.app.ml.training import (
    get_file_hash,
    get_git_info,
    train_model,
)

AUTHOR = "Yassir"
MODEL_NAME = "GradientBoosting"

# First plan: effect of tree depth for two learning-rate / tree-count pairs
CONFIGS = {
    "GB01": {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 3},
    "GB02": {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 1},
    "GB03": {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 2},
    "GB04": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 1},
    "GB05": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 2},
    "GB06": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
}

# Extended plan: complete the 3 x 3 x 3 grid (27 configurations, GB07 to GB27)
for _depth, _rate, _trees in itertools.product(
    (1, 2, 3), (0.05, 0.10, 0.20), (50, 100, 200)
):
    _params = {
        "n_estimators": _trees,
        "learning_rate": _rate,
        "max_depth": _depth,
    }
    if _params not in CONFIGS.values():
        CONFIGS[f"GB{len(CONFIGS) + 1:02d}"] = _params


def build_model(config_id):
    if config_id not in CONFIGS:
        raise ValueError(
            f"Unknown configuration: {config_id}. "
            f"Expected one of {', '.join(CONFIGS)}"
        )

    return GradientBoostingClassifier(
        subsample=1.0,
        min_samples_split=2,
        random_state=RANDOM_STATE,
        **CONFIGS[config_id],
    )


# Readable name in MLflow, e.g. GradientBoosting-GB07-n50-lr0.05-d1
def get_model_name(config_id):
    params = CONFIGS[config_id]
    return (
        f"{MODEL_NAME}-{config_id}-n{params['n_estimators']}"
        f"-lr{params['learning_rate']}-d{params['max_depth']}"
    )


def run_config(config_id):
    return train_model(
        model=build_model(config_id),
        model_name=get_model_name(config_id),
        author=AUTHOR,
    )


# True if the ML code did not change since the given commit
def same_code(commit):
    return subprocess.run(
        ["git", "diff", "--quiet", commit, "HEAD", "--", "backend/app/ml"],
        cwd=ROOT_DIR,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


# Finished run with the same parameters, data and code, or None
def find_run(config_id, experiment_id):
    expected = {
        f"model__{key}": str(value)
        for key, value in build_model(config_id).get_params().items()
    }
    expected.update({
        "train_data_sha256": get_file_hash(TRAIN_PATH),
        "preprocessor_sha256": get_file_hash(PREPROCESSOR_PATH),
        "dvc_lock_sha256": get_file_hash(ROOT_DIR / "dvc.lock"),
    })

    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.author = '{AUTHOR}' "
            f"and tags.model_name = '{get_model_name(config_id)}' "
            "and tags.git_dirty = 'False' "
            "and attributes.status = 'FINISHED'"
        ),
        output_format="list",
    )

    for run in runs:
        params = run.data.params
        if (
            all(params.get(k) == v for k, v in expected.items())
            and same_code(run.data.tags["git_commit"])
        ):
            return run

    return None


# Launch the requested configurations, skipping those already in MLflow
def run_missing(config_ids):
    if get_git_info()["git_dirty"] == "True":
        raise RuntimeError(
            "Uncommitted changes: commit them first so that each "
            "MLflow run can be traced to its exact code."
        )

    experiment = setup_mlflow()
    run_ids = {}

    for config_id in config_ids:
        run = find_run(config_id, experiment.experiment_id)

        if run is not None:
            print(f"{config_id}: already done, skipped")
        else:
            print(f"\n{config_id}: {CONFIGS[config_id]}")
            run_config(config_id)
            run = mlflow.last_active_run()

        run_ids[config_id] = run.info.run_id

    print("\nConfiguration -> Run ID")
    for config_id, run_id in run_ids.items():
        print(f"{config_id} {run_id}")

    return run_ids


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Gradient Boosting experiments"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--list", action="store_true",
        help="show the configurations without training",
    )
    group.add_argument(
        "--config", choices=CONFIGS,
        help="run a single configuration",
    )
    group.add_argument(
        "--all", action="store_true",
        help="run every configuration missing from MLflow",
    )
    args = parser.parse_args(argv)

    if args.list:
        for config_id, params in CONFIGS.items():
            print(config_id, params)
        return

    run_missing(list(CONFIGS) if args.all else [args.config])


if __name__ == "__main__":
    main()
