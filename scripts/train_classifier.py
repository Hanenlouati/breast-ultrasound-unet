"""Benign vs malignant CNN on BUS-BRA, built step by step.

Same patient-level split as the U-Net (train 70% / val 15% / test 15%, seed 42), so the
282 test images stay unseen until the final evaluation.

Stages (each one is a separate command, results in reports/classifier/):
  ablation  start with no regularization, read the curves, then add one fix at a time
  search    random search over architecture + regularization, selected on validation AUC
  final     evaluate the best model ONCE on the test set, make figures, export the model

    .venv/bin/python scripts/train_classifier.py --stage ablation
    .venv/bin/python scripts/train_classifier.py --stage search --trials 12
    .venv/bin/python scripts/train_classifier.py --stage final
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tensorflow as tf  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve  # noqa: E402

from busbra.classifier import build_cnn  # noqa: E402
from busbra.config import IMG_SIZE  # noqa: E402

OUT = ROOT / "reports" / "classifier"
RUNS = OUT / "runs"
CACHE = ROOT / "data" / "processed" / f"cls_{IMG_SIZE}.npz"
MODEL_DIR = ROOT / "models"
SEED = 42

# Regularization added one step at a time (stage "ablation").
# Same block design as the U-Net encoder (4 blocks of 2x conv3x3, filters doubling), but
# 16 filters in the first block instead of 32: ~3x faster on CPU (24 s vs 70 s per epoch).
BASE = dict(depth=4, base_filters=16, convs_per_block=2, dense_units=128, dropout=0.0,
            batchnorm=False, l2=0.0, augment=False, gap=False, lr=1e-3,
            class_weight=False, callbacks=False, epochs=40)
ABLATION = [
    ("A0_no_regularization", {}),
    ("A1_batchnorm_gap", dict(batchnorm=True, gap=True)),
    ("A2_+augmentation", dict(batchnorm=True, gap=True, augment=True, epochs=50)),
    ("A3_+dropout", dict(batchnorm=True, gap=True, augment=True, dropout=0.5, epochs=50)),
    ("A4_+l2_classweight_earlystop", dict(batchnorm=True, gap=True, augment=True, dropout=0.5,
                                          l2=1e-4, class_weight=True, callbacks=True, epochs=80)),
]
# Search space around the best ablation setting (stage "search").
SPACE = dict(depth=[3, 4, 5], base_filters=[16], convs_per_block=[1, 2], dense_units=[64, 128, 256],
             dropout=[0.3, 0.5], l2=[0.0, 1e-4, 1e-3], lr=[1e-3, 3e-4])
SEARCH_FIXED = dict(batchnorm=True, gap=True, augment=True, class_weight=True, callbacks=True, epochs=80)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_data():
    if not CACHE.exists():
        from busbra.data import load_dataset
        data = load_dataset(ROOT / "data/raw/BUSBRA")
        arrays = {}
        for split, (images, _, rows) in data.items():
            arrays[f"x_{split}"] = images
            arrays[f"y_{split}"] = (rows.Pathology == "malignant").to_numpy().astype(np.float32)
            arrays[f"id_{split}"] = rows.ID.to_numpy()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, **arrays)
    d = np.load(CACHE, allow_pickle=True)
    return {s: (d[f"x_{s}"], d[f"y_{s}"], d[f"id_{s}"]) for s in ("train", "val", "test")}


def train(name, cfg, data, save_model=False):
    set_seed()
    (x_tr, y_tr, _), (x_va, y_va, _) = data["train"], data["val"]
    arch = {k: cfg[k] for k in ("depth", "base_filters", "convs_per_block", "dense_units",
                                "dropout", "batchnorm", "l2", "augment", "gap")}
    model = build_cnn(IMG_SIZE, **arch)
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["lr"]), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc"), "accuracy"])
    callbacks = []
    if cfg["callbacks"]:
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=5),
            tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=15, restore_best_weights=True),
        ]
    class_weight = None
    if cfg["class_weight"]:  # 1268 benign vs 607 malignant: weight the rarer class up
        pos = y_tr.mean()
        class_weight = {0: 0.5 / (1 - pos), 1: 0.5 / pos}
    t0 = time.time()
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=cfg["epochs"], batch_size=32,
                     class_weight=class_weight, callbacks=callbacks, verbose=0, shuffle=True)
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items() if k != "learning_rate"}
    best = int(np.argmax(h["val_auc"]))
    p_va = model.predict(x_va, verbose=0).ravel()
    p_tr = model.predict(x_tr, verbose=0).ravel()
    result = {
        "name": name, "config": cfg, "params": int(model.count_params()),
        "epochs_run": len(h["loss"]), "best_epoch": best + 1, "minutes": round((time.time() - t0) / 60, 1),
        # AUC of the weights the model ends with (best weights if early stopping restored them)
        "train_auc": round(float(roc_auc_score(y_tr, p_tr)), 4),
        "val_auc": round(float(roc_auc_score(y_va, p_va)), 4),
        "final_epoch_train_loss": round(h["loss"][-1], 4), "final_epoch_val_loss": round(h["val_loss"][-1], 4),
        "min_val_loss_epoch": int(np.argmin(h["val_loss"])) + 1,
        "history": h,
    }
    result["gap_auc"] = round(result["train_auc"] - result["val_auc"], 4)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{name}.json").write_text(json.dumps(result, indent=1))
    if save_model:
        MODEL_DIR.mkdir(exist_ok=True)
        model.save(MODEL_DIR / "cnn_busbra.keras")
    print(f"{name:34} params {result['params']:>9,}  epochs {result['epochs_run']:>3}  "
          f"train AUC {result['train_auc']:.3f}  val AUC {result['val_auc']:.3f}  gap {result['gap_auc']:+.3f}  "
          f"({result['minutes']} min)", flush=True)
    log_mlflow(result)
    return result, model


def log_mlflow(result):
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("busbra-cnn-classifier")
    with mlflow.start_run(run_name=result["name"]):
        mlflow.log_params({k: v for k, v in result["config"].items()})
        mlflow.log_param("n_params", result["params"])
        for k in ("loss", "val_loss", "auc", "val_auc", "accuracy", "val_accuracy"):
            for step, v in enumerate(result["history"].get(k, []), 1):
                mlflow.log_metric(k, v, step=step)
        mlflow.log_metrics({"final_train_auc": result["train_auc"], "final_val_auc": result["val_auc"],
                            "gap_auc": result["gap_auc"]})


def stage_ablation(data):
    for name, change in ABLATION:
        train(name, {**BASE, **change}, data)


def stage_search(data, trials):
    rng = random.Random(SEED)
    seen = set()
    for i in range(trials):
        while True:
            cfg = {k: rng.choice(v) for k, v in SPACE.items()}
            key = json.dumps(cfg, sort_keys=True)
            if key not in seen:
                seen.add(key)
                break
        train(f"S{i:02d}", {**BASE, **SEARCH_FIXED, **cfg}, data)


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def scores(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": round(thr, 3), "accuracy": round((tp + tn) / len(y), 3),
            "sensitivity": round(tp / (tp + fn), 3), "specificity": round(tn / (tn + fp), 3),
            "f1": round(float(f1_score(y, pred)), 3), "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def bootstrap_auc(y, p, n=2000):
    rng = np.random.default_rng(SEED)
    aucs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            aucs.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.percentile(aucs, 2.5)), 3), round(float(np.percentile(aucs, 97.5)), 3)]


def stage_final(data):
    runs = [json.loads(f.read_text()) for f in sorted(RUNS.glob("*.json"))]
    best = max(runs, key=lambda r: r["val_auc"])
    print(f"best on validation: {best['name']} (val AUC {best['val_auc']})")
    _, model = train("FINAL_" + best["name"], best["config"], data, save_model=True)
    (x_va, y_va, _), (x_te, y_te, _) = data["val"], data["test"]
    p_va = model.predict(x_va, verbose=0).ravel()
    p_te = model.predict(x_te, verbose=0).ravel()
    thr = youden_threshold(y_va, p_va)       # chosen on validation, never on test
    report = {
        "selected_run": best["name"], "config": best["config"], "params": best["params"],
        "n_test_images": int(len(y_te)), "n_test_malignant": int(y_te.sum()),
        "test_auc": round(float(roc_auc_score(y_te, p_te)), 3), "test_auc_95ci": bootstrap_auc(y_te, p_te),
        "val_auc": round(float(roc_auc_score(y_va, p_va)), 3),
        "at_0.5": scores(y_te, p_te, 0.5), "at_val_youden": scores(y_te, p_te, thr),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=1))
    np.save(OUT / "test_probs.npy", p_te)
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ablation", "search", "final", "all"], required=True)
    ap.add_argument("--trials", type=int, default=12)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    print({s: (len(v[1]), int(v[1].sum())) for s, v in data.items()}, "(images, malignant)", flush=True)
    {"ablation": lambda: stage_ablation(data), "search": lambda: stage_search(data, args.trials),
     "final": lambda: stage_final(data),
     "all": lambda: (stage_ablation(data), stage_search(data, args.trials), stage_final(data))}[args.stage]()
