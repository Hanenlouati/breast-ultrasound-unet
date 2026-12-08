"""Train the U-Net on BUS-BRA, then evaluate it on the held-out test patients.

Usage:  python train.py [--epochs 40] [--batch-size 16]
Outputs: models/unet_busbra.keras, reports/metrics.json, reports/history.png, reports/examples.png
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from busbra.data import IMG_SIZE, load_dataset  # noqa: E402
from busbra.metrics import bce_dice_loss, dice_coef, dice_iou_per_image  # noqa: E402
from busbra.model import build_unet  # noqa: E402


def augment(image, mask):
    """Random flips and brightness/contrast changes, applied to image and mask together."""
    if tf.random.uniform(()) > 0.5:
        image, mask = tf.image.flip_left_right(image), tf.image.flip_left_right(mask)
    image = tf.image.random_brightness(image, 0.1)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    return tf.clip_by_value(image, 0.0, 1.0), mask


def make_ds(images, masks, batch_size, training):
    ds = tf.data.Dataset.from_tensor_slices((images, masks))
    if training:
        ds = ds.shuffle(len(images), seed=42).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["loss", "dice_coef"]):
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_examples(images, masks, preds, dice, path, n=6):
    # Show a spread of cases: best, median and worst Dice.
    order = np.argsort(dice)
    picks = np.unique(np.r_[order[-2:], order[len(order) // 2 - 1 : len(order) // 2 + 1], order[:2]])[:n]
    fig, axes = plt.subplots(len(picks), 3, figsize=(8, 2.7 * len(picks)))
    for row, i in zip(axes, picks):
        for ax, img, title in zip(row, [images[i], masks[i], preds[i]], ["image", "true mask", f"predicted (Dice {dice[i]:.2f})"]):
            ax.imshow(img[..., 0], cmap="gray")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base-filters", type=int, default=16)
    parser.add_argument("--data", default="data/raw/BUSBRA")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--track", action="store_true", help="log the run to MLflow (pip install mlflow)")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    data = load_dataset(args.data)
    for name, (x, _, rows) in data.items():
        print(f"{name}: {len(x)} images from {rows.Case.nunique()} patients")

    (x_tr, y_tr, _), (x_va, y_va, _), (x_te, y_te, rows_te) = data["train"], data["val"], data["test"]

    # base_filters=16 keeps training practical on a laptop CPU (~4x cheaper than 32).
    model = build_unet(IMG_SIZE, base_filters=args.base_filters)
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss=bce_dice_loss, metrics=[dice_coef])

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "models/unet_busbra.keras", monitor="val_dice_coef", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_dice_coef", mode="max", factor=0.5, patience=4),
        tf.keras.callbacks.EarlyStopping(monitor="val_dice_coef", mode="max", patience=10, restore_best_weights=True),
    ]
    history = model.fit(
        make_ds(x_tr, y_tr, args.batch_size, training=True),
        validation_data=make_ds(x_va, y_va, args.batch_size, training=False),
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )
    plot_history(history.history, "reports/history.png")

    # Evaluate the best checkpoint on patients the model has never seen.
    best = tf.keras.models.load_model("models/unet_busbra.keras", compile=False)
    preds = (best.predict(x_te, batch_size=args.batch_size, verbose=0) >= 0.5).astype(np.float32)
    dice, iou = dice_iou_per_image(y_te, preds)

    metrics = {
        "test_images": int(len(x_te)),
        "test_patients": int(rows_te.Case.nunique()),
        "dice_mean": float(dice.mean()),
        "dice_median": float(np.median(dice)),
        "iou_mean": float(iou.mean()),
        "by_pathology": {
            p: {"n": int((rows_te.Pathology == p).sum()), "dice_mean": float(dice[rows_te.Pathology == p].mean())}
            for p in sorted(rows_te.Pathology.unique())
        },
        "epochs_trained": len(history.history["loss"]),
        "img_size": IMG_SIZE,
    }
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    plot_examples(x_te, y_te, preds, dice, "reports/examples.png")

    if args.track:
        from busbra.tracking import log_run

        params = {
            "epochs_max": args.epochs,
            "batch_size": args.batch_size,
            "base_filters": args.base_filters,
            "learning_rate": args.lr,
            "img_size": IMG_SIZE,
            "loss": "bce+dice",
            "seed": 42,
        }
        log_run(
            params,
            {k: v for k, v in history.history.items() if k != "learning_rate"},
            metrics,
            artifacts=["reports/metrics.json", "reports/history.png", "reports/examples.png"],
        )

    # Save a few test images as examples for the web app (dataset is CC BY 4.0).
    ex_dir = Path("examples")
    ex_dir.mkdir(exist_ok=True)
    order = np.argsort(dice)
    for i in [order[-1], order[-3], order[len(order) // 2]]:
        shutil.copy(Path(args.data) / "Images" / f"{rows_te.ID[i]}.png", ex_dir / f"{rows_te.ID[i]}.png")


if __name__ == "__main__":
    main()
