"""Figures and tables for the CNN classifier (run after train_classifier.py --stage all).

  reports/classifier/ablation_curves.png   train vs validation loss and AUC for each ablation step
  reports/classifier/roc_confusion.png     test ROC curve + confusion matrix
  reports/classifier/summary.md            ablation table, search table, layer table, test scores
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "reports" / "classifier"
RUNS = OUT / "runs"

runs = {f.stem: json.loads(f.read_text()) for f in sorted(RUNS.glob("*.json"))}
ablation = [r for n, r in runs.items() if n.startswith("A")]
search = sorted([r for n, r in runs.items() if n.startswith("S")], key=lambda r: -r["val_auc"])
metrics = json.loads((OUT / "metrics.json").read_text())


def verdict(r):
    h = r["history"]
    best_loss_ep = int(np.argmin(h["val_loss"])) + 1
    rising = h["val_loss"][-1] - min(h["val_loss"])
    if r["train_auc"] < 0.75 and r["val_auc"] < 0.75:
        return "underfits (both scores low)"
    if r["gap_auc"] > 0.10 or rising > 0.15:
        return f"overfits (val loss lowest at epoch {best_loss_ep}, then rises)"
    return "good fit (small gap)"


# 1. Ablation curves
fig, axes = plt.subplots(2, len(ablation), figsize=(3.4 * len(ablation), 6), sharey="row")
for j, r in enumerate(ablation):
    h = r["history"]
    ep = range(1, len(h["loss"]) + 1)
    axes[0, j].plot(ep, h["loss"], label="train")
    axes[0, j].plot(ep, h["val_loss"], label="validation")
    axes[0, j].set_title(r["name"].split("_", 1)[1].replace("_", " "), fontsize=9)
    axes[1, j].plot(ep, h["auc"], label="train")
    axes[1, j].plot(ep, h["val_auc"], label="validation")
    axes[1, j].set_xlabel("epoch")
axes[0, 0].set_ylabel("loss")
axes[1, 0].set_ylabel("AUC")
axes[0, 0].set_ylim(0, 1.5)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Adding regularization step by step (train vs validation)")
fig.tight_layout()
fig.savefig(OUT / "ablation_curves.png", dpi=130)

# 2. ROC + confusion matrix on the test set
from sklearn.metrics import roc_curve  # noqa: E402

y = np.load(ROOT / "data" / "processed" / "cls_128.npz", allow_pickle=True)["y_test"]
p = np.load(OUT / "test_probs.npy")
fpr, tpr, _ = roc_curve(y, p)
c = metrics["at_val_youden"]["confusion"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
a1.plot(fpr, tpr, lw=2, label=f"CNN (AUC {metrics['test_auc']:.2f})")
a1.plot([0, 1], [0, 1], "--", color="gray", label="chance")
a1.set_xlabel("false positive rate (1 - specificity)")
a1.set_ylabel("true positive rate (sensitivity)")
a1.set_title(f"ROC, test set ({metrics['n_test_images']} images, unseen patients)")
a1.legend()
cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
a2.imshow(cm, cmap="Blues")
for i in range(2):
    for k in range(2):
        a2.text(k, i, cm[i, k], ha="center", va="center", fontsize=14,
                color="white" if cm[i, k] > cm.max() / 2 else "black")
a2.set_xticks([0, 1], ["benign", "malignant"])
a2.set_yticks([0, 1], ["benign", "malignant"])
a2.set_xlabel("predicted")
a2.set_ylabel("true")
a2.set_title(f"Confusion matrix (threshold {metrics['at_val_youden']['threshold']}, chosen on validation)")
fig.tight_layout()
fig.savefig(OUT / "roc_confusion.png", dpi=130)

# 3. Layer table of the final model
import tensorflow as tf  # noqa: E402

model = tf.keras.models.load_model(ROOT / "models" / "cnn_busbra.keras", compile=False)
layer_rows = []
for layer in model.layers:
    if layer.name == "augmentation" or layer.__class__.__name__ == "InputLayer":
        continue
    shape = tuple(layer.output.shape[1:])
    detail = ""
    if hasattr(layer, "filters"):
        detail = f"{layer.filters} filters, {layer.kernel_size[0]}x{layer.kernel_size[1]}"
    elif hasattr(layer, "units"):
        detail = f"{layer.units} neurons"
    elif hasattr(layer, "rate"):
        detail = f"rate {layer.rate}"
    layer_rows.append(f"| {layer.__class__.__name__} | {detail} | {shape} | {layer.count_params():,} |")

# 4. Summary markdown
def row(r):
    return (f"| {r['name']} | {r['params']:,} | {r['epochs_run']} | {r['train_auc']:.3f} | "
            f"{r['val_auc']:.3f} | {r['gap_auc']:+.3f} | {verdict(r)} |")


cfg_keys = ("depth", "base_filters", "convs_per_block", "dense_units", "dropout", "l2", "lr")
lines = ["# CNN classifier: benign vs malignant (BUS-BRA)", "",
         "## Ablation: regularization added one step at a time", "",
         "| Step | Params | Epochs | Train AUC | Val AUC | Gap | Diagnosis |", "|---|---|---|---|---|---|---|"]
lines += [row(r) for r in ablation]
lines += ["", "## Random search (selected on validation AUC)", "",
          "| Run | " + " | ".join(cfg_keys) + " | Params | Val AUC | Gap |",
          "|---|" + "---|" * (len(cfg_keys) + 3)]
for r in search:
    cfg = r["config"]
    lines.append(f"| {r['name']} | " + " | ".join(str(cfg[k]) for k in cfg_keys)
                 + f" | {r['params']:,} | {r['val_auc']:.3f} | {r['gap_auc']:+.3f} |")
t = metrics["at_val_youden"]
lines += ["", f"## Final model: {metrics['selected_run']} ({metrics['params']:,} parameters)", "",
          "| Layer | Setting | Output shape | Params |", "|---|---|---|---|", *layer_rows, "",
          f"## Test set (evaluated once): {metrics['n_test_images']} images, {metrics['n_test_malignant']} malignant", "",
          "| Metric | Value |", "|---|---|",
          f"| AUC | {metrics['test_auc']} (95% CI {metrics['test_auc_95ci'][0]}–{metrics['test_auc_95ci'][1]}) |",
          f"| Threshold (from validation) | {t['threshold']} |",
          f"| Sensitivity (malignant found) | {t['sensitivity']} |",
          f"| Specificity (benign cleared) | {t['specificity']} |",
          f"| Accuracy | {t['accuracy']} |", f"| F1 (malignant) | {t['f1']} |",
          f"| At threshold 0.5 | sens {metrics['at_0.5']['sensitivity']}, spec {metrics['at_0.5']['specificity']}, acc {metrics['at_0.5']['accuracy']} |"]
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
