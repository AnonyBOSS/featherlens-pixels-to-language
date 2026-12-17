"""MLflow logging for the from-scratch classifier's training and tuning runs.

The pretrained, captioning and colorization trainers already log to MLflow;
this module gives the scratch CLI path (``train`` with a YAML config and
``tune``) the same local file-store tracking so every run is recorded.
"""

from __future__ import annotations

import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

SCRATCH_EXPERIMENT = "featherlens-t1-scratch"
TUNING_EXPERIMENT = "featherlens-t1-scratch-tuning"


def _mlflow(tracking_dir: Path):
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow

    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.resolve().as_uri())
    return mlflow


def _flat_params(prefix: str, values: Mapping[str, Any]) -> dict[str, str]:
    return {f"{prefix}.{key}": str(value) for key, value in values.items()}


def log_scratch_training(
    output_dir: Path,
    *,
    model_config: Any,
    train_config: Any,
    reports: Iterable[Any],
    final_metrics: Mapping[str, float],
    artifacts: Iterable[Path] = (),
    run_name: str | None = None,
) -> str:
    """Log one scratch training run and return its MLflow run id."""
    mlflow = _mlflow(Path(output_dir) / "mlruns")
    mlflow.set_experiment(SCRATCH_EXPERIMENT)
    params: dict[str, str] = {}
    for prefix, config in (("model", model_config), ("training", train_config)):
        params.update(_flat_params(prefix, asdict(config) if is_dataclass(config) else dict(config)))
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        for report in reports:
            mlflow.log_metrics(
                {
                    "train_loss": float(report.train_loss),
                    "train_accuracy": float(report.train_accuracy),
                    "val_loss": float(report.val_loss),
                    "val_accuracy": float(report.val_accuracy),
                    "learning_rate": float(report.learning_rate),
                },
                step=int(report.epoch),
            )
        mlflow.log_metrics({f"final_val_{key}": float(value) for key, value in final_metrics.items()
                            if isinstance(value, (int, float))})
        for path in artifacts:
            if Path(path).is_file():
                mlflow.log_artifact(str(path))
        return run.info.run_id


def log_tuning(output_dir: Path, results: Iterable[Any], *, epochs_per_trial: int) -> list[str]:
    """Log every Grid/Random Search trial as its own run, tagged by method."""
    mlflow = _mlflow(Path(output_dir) / "mlruns")
    mlflow.set_experiment(TUNING_EXPERIMENT)
    run_ids: list[str] = []
    for result in results:
        for trial in result.trials:
            with mlflow.start_run(run_name=f"{result.method}-{trial.trial_id}") as run:
                mlflow.set_tags({"search_method": result.method,
                                 "is_best": str(trial.trial_id == result.best_trial.trial_id)})
                mlflow.log_params({**{k: str(v) for k, v in trial.params.items()},
                                   "epochs_per_trial": str(epochs_per_trial)})
                mlflow.log_metrics({"best_val_accuracy": float(trial.best_val_accuracy),
                                    "best_epoch": float(trial.best_epoch),
                                    "duration_seconds": float(trial.duration_seconds)})
                run_ids.append(run.info.run_id)
    return run_ids
