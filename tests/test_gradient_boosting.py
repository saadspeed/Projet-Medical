"""Offline tests: synthetic data and MLflow doubles only."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from backend.app.ml import training
from backend.app.ml.algorithms import gradient_boosting as gb


def fake_run(config_id, **changes):
    params = {
        f"model__{k}": str(v)
        for k, v in gb.build_model(config_id).get_params().items()
    }
    params.update(
        train_data_sha256="hash",
        preprocessor_sha256="hash",
        dvc_lock_sha256="hash",
    )
    params.update(changes)
    return SimpleNamespace(
        info=SimpleNamespace(run_id=f"run-{config_id}"),
        data=SimpleNamespace(params=params, tags={"git_commit": "abc"}),
    )


@pytest.fixture
def offline(monkeypatch):
    """Clean Git state, no network, and a recording train_model."""
    state = SimpleNamespace(existing=[], trained=[], same_code=True)

    def fake_train(model, model_name, author):
        state.trained.append((model, model_name, author))

    fake_mlflow = MagicMock()
    fake_mlflow.search_runs.side_effect = lambda **_: state.existing
    fake_mlflow.last_active_run.return_value.info.run_id = "new-run"

    monkeypatch.setattr(gb, "mlflow", fake_mlflow)
    monkeypatch.setattr(gb, "setup_mlflow", MagicMock())
    monkeypatch.setattr(gb, "train_model", fake_train)
    monkeypatch.setattr(gb, "get_git_info", lambda: {"git_dirty": "False"})
    monkeypatch.setattr(gb, "get_file_hash", lambda path: "hash")
    monkeypatch.setattr(gb, "same_code", lambda commit: state.same_code)
    return state


def test_plan_is_the_complete_grid():
    assert list(gb.CONFIGS) == [f"GB{i:02d}" for i in range(1, 28)]
    assert len({tuple(c.values()) for c in gb.CONFIGS.values()}) == 27


def test_first_plan_is_unchanged():
    assert [tuple(c.values()) for c in gb.CONFIGS.values()][:6] == [
        (100, 0.10, 3), (100, 0.10, 1), (100, 0.10, 2),
        (200, 0.05, 1), (200, 0.05, 2), (200, 0.05, 3),
    ]


@pytest.mark.parametrize("config_id", gb.CONFIGS)
def test_build_model(config_id):
    params = gb.build_model(config_id).get_params()
    assert params["random_state"] == 42
    assert params["subsample"] == 1.0
    assert params["min_samples_split"] == 2
    assert gb.CONFIGS[config_id].items() <= params.items()


def test_invalid_configuration():
    with pytest.raises(ValueError, match="GB99"):
        gb.build_model("GB99")
    with pytest.raises(SystemExit):
        gb.main(["--config", "GB99"])
    with pytest.raises(SystemExit):
        gb.main([])


def test_list_does_not_train(offline, capsys):
    gb.main(["--list"])
    assert "GB06" in capsys.readouterr().out
    assert offline.trained == []


def test_single_configuration_uses_shared_pipeline(offline):
    gb.main(["--config", "GB02"])
    (model, model_name, author), = offline.trained
    assert model_name == "GradientBoosting-GB02-n100-lr0.1-d1"
    assert author == "Yassir"
    assert model.max_depth == 1


def test_all_only_runs_missing_configurations(offline):
    offline.existing = [fake_run("GB01"), fake_run("GB03")]
    run_ids = gb.run_missing(list(gb.CONFIGS))
    assert len(offline.trained) == len(gb.CONFIGS) - 2
    assert run_ids["GB01"] == "run-GB01"
    assert run_ids["GB02"] == "new-run"


def test_run_with_other_data_or_code_is_not_reused(offline):
    offline.existing = [fake_run("GB01", train_data_sha256="other")]
    assert gb.find_run("GB01", "1") is None
    offline.existing = [fake_run("GB01")]
    assert gb.find_run("GB01", "1") is not None
    offline.same_code = False
    assert gb.find_run("GB01", "1") is None


def test_uncommitted_code_is_refused(offline, monkeypatch):
    monkeypatch.setattr(gb, "get_git_info", lambda: {"git_dirty": "True"})
    with pytest.raises(RuntimeError, match="commit"):
        gb.main(["--all"])
    assert offline.trained == []


def test_real_classifier_through_shared_training(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    data["target"] = (data["a"] > 0).astype(int)
    data.to_csv(tmp_path / "train.csv", index=False)
    joblib.dump(StandardScaler(), tmp_path / "prep.joblib")

    fake_mlflow = MagicMock()
    monkeypatch.setattr(training, "mlflow", fake_mlflow)
    monkeypatch.setattr(training, "setup_mlflow", MagicMock())
    monkeypatch.setattr(training, "TRAIN_PATH", tmp_path / "train.csv")
    monkeypatch.setattr(training, "PREPROCESSOR_PATH", tmp_path / "prep.joblib")

    results = gb.run_config("GB02")

    assert len(results) == 12
    assert results["cv_roc_auc_mean"] > 0.95
    fake_mlflow.start_run.assert_called_once_with(
        run_name="Yassir-GradientBoosting-GB02-n100-lr0.1-d1"
    )
    fake_mlflow.sklearn.log_model.assert_called_once()
