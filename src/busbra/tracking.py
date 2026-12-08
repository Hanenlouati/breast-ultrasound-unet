"""Experiment tracking with MLflow (optional: pip install mlflow).

Each training run records its settings (params), its learning curves and test scores
(metrics) and its figures (artifacts), so runs can be compared in the MLflow UI:

    mlflow ui      # → http://localhost:5000
"""
from pathlib import Path

EXPERIMENT = "busbra-unet"


def log_run(params, history, test_metrics, artifacts=(), run_name=None):
    """params: dict; history: {metric: [value per epoch]}; test_metrics: metrics.json content."""
    import mlflow

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        for name, values in history.items():
            for epoch, value in enumerate(values, start=1):
                mlflow.log_metric(name, float(value), step=epoch)
        mlflow.log_metrics(
            {
                "test_dice_mean": test_metrics["dice_mean"],
                "test_dice_median": test_metrics["dice_median"],
                "test_iou_mean": test_metrics["iou_mean"],
                **{f"test_dice_{p}": v["dice_mean"] for p, v in test_metrics["by_pathology"].items()},
            }
        )
        for path in artifacts:
            if Path(path).exists():
                mlflow.log_artifact(str(path))
