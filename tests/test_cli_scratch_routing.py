"""Scratch YAML configs must reach the scratch trainer even with path overrides."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src import cli


class _Reached(Exception):
    pass


def _capture_scratch_config(monkeypatch):
    seen = {}

    def loaders(cfg):
        seen["cfg"] = cfg
        raise _Reached

    def forbidden(*args, **kwargs):
        raise AssertionError("a YAML config must not reach the pretrained JSON runner")

    monkeypatch.setattr(cli, "_build_loaders_from_config", loaders)
    monkeypatch.setattr("src.training.experiment.run_training", forbidden)
    return seen


def _yaml(tmp_path: Path) -> Path:
    config = tmp_path / "cls.yaml"
    config.write_text(
        "data:\n  prepared_dir: preparation\n  batch_size: 4\n"
        f"output_dir: {tmp_path / 'from_yaml'}\n",
        encoding="utf-8",
    )
    return config


def test_yaml_with_run_and_prepared_dir_routes_to_scratch(monkeypatch, tmp_path, capsys):
    seen = _capture_scratch_config(monkeypatch)
    code = cli.main(["train", "--config", str(_yaml(tmp_path)),
                     "--prepared-dir", str(tmp_path / "prep"), "--run-dir", str(tmp_path / "run")])
    assert code == 1 and "_Reached" in capsys.readouterr().err
    assert seen["cfg"]["data"]["prepared_dir"] == str(tmp_path / "prep")
    assert seen["cfg"]["data"]["batch_size"] == 4
    assert seen["cfg"]["output_dir"] == str(tmp_path / "run")
    assert (tmp_path / "run").is_dir() and not (tmp_path / "from_yaml").exists()


def test_yaml_without_overrides_keeps_config_paths(monkeypatch, tmp_path):
    seen = _capture_scratch_config(monkeypatch)
    cli.main(["train", "--config", str(_yaml(tmp_path))])
    assert seen["cfg"]["data"]["prepared_dir"] == "preparation"
    assert seen["cfg"]["output_dir"] == str(tmp_path / "from_yaml")


def test_tune_accepts_overrides(monkeypatch, tmp_path):
    seen = _capture_scratch_config(monkeypatch)
    code = cli.main(["tune", "--config", str(_yaml(tmp_path)), "--run-dir", str(tmp_path / "run"),
                     "--prepared-dir", str(tmp_path / "prep"), "--device", "cpu", "--tracking", "json"])
    assert code == 1
    assert seen["cfg"]["output_dir"] == str(tmp_path / "run")
    assert (tmp_path / "run" / "tuning").is_dir()


def test_json_config_still_uses_pretrained_runner_with_repo_default(monkeypatch, tmp_path, capsys):
    received = {}

    def training(prepared_dir, run_dir, config, **kwargs):
        received["prepared_dir"] = Path(prepared_dir)
        return {"status": "completed"}

    monkeypatch.setattr("src.training.experiment.run_training", training)
    config = tmp_path / "run.json"
    config.write_text("{}", encoding="utf-8")
    assert cli.main(["train", "--config", str(config), "--device", "cpu", "--tracking", "json"]) == 0
    assert received["prepared_dir"] == Path("preparation")


def test_scratch_tracking_logs_training_and_tuning(tmp_path):
    pytest.importorskip("mlflow")
    from src.training.scratch_tracking import log_scratch_training, log_tuning
    from src.training.tuning import TrialResult, TuningResult

    reports = [SimpleNamespace(epoch=e, train_loss=1.0 / e, train_accuracy=0.1 * e, val_loss=1.2 / e,
                               val_accuracy=0.08 * e, learning_rate=1e-3) for e in (1, 2)]
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text("{}", encoding="utf-8")
    run_id = log_scratch_training(tmp_path, model_config={"activation": "relu"},
                                  train_config={"epochs": 2}, reports=reports,
                                  final_metrics={"accuracy": 0.16, "note": "skipped"},
                                  artifacts=[metrics_file])
    assert run_id and (tmp_path / "mlruns").is_dir()

    trial = TrialResult(trial_id=0, params={"optimizer": "adam"}, best_val_accuracy=0.2,
                        best_epoch=1, duration_seconds=1.5)
    grid = TuningResult(method="grid", trials=(trial,), best_trial=trial, total_time_seconds=1.5)
    rand = TuningResult(method="random", trials=(trial, trial), best_trial=trial, total_time_seconds=3.0)
    assert len(log_tuning(tmp_path / "tuning", (grid, rand), epochs_per_trial=1)) == 3

    import mlflow
    mlflow.set_tracking_uri((tmp_path / "mlruns").resolve().as_uri())
    run = mlflow.get_run(run_id)
    assert run.data.params["model.activation"] == "relu"
    assert run.data.metrics["final_val_accuracy"] == pytest.approx(0.16)
