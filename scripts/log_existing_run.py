"""Import the already-trained run into MLflow, without retraining.

Reads the per-epoch values from reports/train.log and the test scores from
reports/metrics.json.

Usage:  python scripts/log_existing_run.py      then:  mlflow ui
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from busbra.tracking import log_run  # noqa: E402

EPOCH_LINE = re.compile(r"dice_coef: ([\d.]+) - loss: ([\d.]+) - val_dice_coef: ([\d.]+) - val_loss: ([\d.]+)")

history = {"dice_coef": [], "loss": [], "val_dice_coef": [], "val_loss": []}
for line in (ROOT / "reports" / "train.log").read_text().splitlines():
    match = EPOCH_LINE.search(line)
    if match:
        for key, value in zip(history, match.groups()):
            history[key].append(float(value))

metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
params = {
    "epochs_max": 40,
    "batch_size": 16,
    "base_filters": 16,
    "learning_rate": 1e-3,
    "img_size": metrics["img_size"],
    "loss": "bce+dice",
    "seed": 42,
}
log_run(
    params,
    history,
    metrics,
    artifacts=[ROOT / "reports" / f for f in ("metrics.json", "history.png", "examples.png")],
    run_name="baseline-unet16",
)
print(f"Logged {len(history['loss'])} epochs; test Dice {metrics['dice_mean']:.3f}")
