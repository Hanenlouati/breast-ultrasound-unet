"""Transfer learning for benign vs malignant: ImageNet-pretrained EfficientNetB0, 224x224 input.

Same patient-level split and same evaluation as scripts/train_classifier.py (scratch CNN):
  phase 1  backbone frozen, train only the new head (feature extraction)      -> shared by all runs
  phase 2  unfreeze the top of the backbone, fine-tune with a small learning rate (a few settings)
  final    pick the setting with the best VALIDATION AUC, evaluate it ONCE on the test set

    .venv/bin/python scripts/train_transfer.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import tensorflow as tf  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from busbra.transfer import build_transfer, unfreeze_top  # noqa: E402
from train_classifier import bootstrap_auc, scores, set_seed, youden_threshold  # noqa: E402

SIZE = 224
OUT = ROOT / "reports" / "transfer"
CACHE = ROOT / "data" / "processed" / f"cls_{SIZE}.npz"
MODEL = ROOT / "models" / "cnn_transfer.keras"
HEAD_EPOCHS = 15
FINETUNE = [  # (name, first unfrozen block, learning rate)
    ("F1_top_block6+_lr1e-4", "block6a", 1e-4),
    ("F2_top_block5+_lr3e-5", "block5a", 3e-5),
    ("F3_top_block4+_lr3e-5", "block4a", 3e-5),
]


def load_data():
    if not CACHE.exists():
        from busbra.data import load_dataset
        data = load_dataset(ROOT / "data/raw/BUSBRA", size=SIZE)
        arrays = {}
        for split, (images, _, rows) in data.items():
            arrays[f"x_{split}"] = images
            arrays[f"y_{split}"] = (rows.Pathology == "malignant").to_numpy().astype(np.float32)
            arrays[f"id_{split}"] = rows.ID.to_numpy()
        np.savez_compressed(CACHE, **arrays)
    d = np.load(CACHE, allow_pickle=True)
    return {s: (d[f"x_{s}"], d[f"y_{s}"], d[f"id_{s}"]) for s in ("train", "val", "test")}


def fit(model, data, lr, epochs, patience):
    (x_tr, y_tr, _), (x_va, y_va, _) = data["train"], data["val"]
    pos = y_tr.mean()
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc"), "accuracy"])
    cbs = [tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=4),
           tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience,
                                            restore_best_weights=True)]
    h = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=epochs, batch_size=32, verbose=0,
                  class_weight={0: 0.5 / (1 - pos), 1: 0.5 / pos}, callbacks=cbs)
    return {k: [float(v) for v in vals] for k, vals in h.history.items() if k != "learning_rate"}


def auc(model, x, y):
    return round(float(roc_auc_score(y, model.predict(x, verbose=0).ravel())), 3)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    (x_tr, y_tr, _), (x_va, y_va, _), (x_te, y_te, _) = data["train"], data["val"], data["test"]
    print({s: (len(v[1]), int(v[1].sum())) for s, v in data.items()}, flush=True)

    # Phase 1: frozen backbone, train the head only.
    set_seed()
    model, base = build_transfer(SIZE)
    t0 = time.time()
    h1 = fit(model, data, 1e-3, HEAD_EPOCHS, patience=6)
    head_weights = model.get_weights()
    phase1 = {"train_auc": auc(model, x_tr, y_tr), "val_auc": auc(model, x_va, y_va),
              "epochs": len(h1["loss"]), "minutes": round((time.time() - t0) / 60, 1),
              "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)), "history": h1}
    print("phase 1 (frozen):", {k: v for k, v in phase1.items() if k != "history"}, flush=True)

    runs, best = [], None
    for name, block, lr in FINETUNE:
        set_seed()
        model.set_weights(head_weights)
        unfreeze_top(base, block)
        t0 = time.time()
        h2 = fit(model, data, lr, 30, patience=8)
        run = {"name": name, "from_block": block, "lr": lr,
               "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
               "train_auc": auc(model, x_tr, y_tr), "val_auc": auc(model, x_va, y_va),
               "epochs": len(h2["loss"]), "minutes": round((time.time() - t0) / 60, 1), "history": h2}
        print(name, {k: v for k, v in run.items() if k != "history"}, flush=True)
        runs.append(run)
        if best is None or run["val_auc"] > best["val_auc"]:
            best = run
            model.save(MODEL)
        base.trainable = False

    # Final: the best fine-tuned model, evaluated once on the test set.
    model = tf.keras.models.load_model(MODEL, compile=False)
    p_va = model.predict(x_va, verbose=0).ravel()
    p_te = model.predict(x_te, verbose=0).ravel()
    thr = youden_threshold(y_va, p_va)
    report = {"selected_run": best["name"], "backbone": "EfficientNetB0 (ImageNet)", "img_size": SIZE,
              "params": int(model.count_params()), "trainable_params": best["trainable_params"],
              "n_test_images": int(len(y_te)), "n_test_malignant": int(y_te.sum()),
              "test_auc": round(float(roc_auc_score(y_te, p_te)), 3), "test_auc_95ci": bootstrap_auc(y_te, p_te),
              "val_auc": round(float(roc_auc_score(y_va, p_va)), 3),
              "at_0.5": scores(y_te, p_te, 0.5), "at_val_youden": scores(y_te, p_te, thr)}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=1))
    (OUT / "runs.json").write_text(json.dumps({"phase1": phase1, "finetune": runs}, indent=1))
    np.save(OUT / "test_probs.npy", p_te)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
