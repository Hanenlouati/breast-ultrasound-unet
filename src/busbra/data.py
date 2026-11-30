"""Loading the BUS-BRA dataset and splitting it by patient."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from busbra.config import IMG_SIZE


def load_image(path, size=IMG_SIZE):
    """Grayscale ultrasound image -> float32 array (size, size, 1) in [0, 1]."""
    img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[..., None] / 255.0


def load_mask(path, size=IMG_SIZE):
    """Binary mask -> float32 array (size, size, 1) with values 0 or 1."""
    mask = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return (np.asarray(mask) > 0).astype(np.float32)[..., None]


def split_by_patient(meta, val_frac=0.15, test_frac=0.15, seed=42):
    """Split rows into train/val/test so that one patient never appears in two splits.

    BUS-BRA often has 2 images per patient (left/right views). Splitting by image
    would leak a patient into both train and test and inflate the scores.
    """
    cases = meta.groupby("Case")["Pathology"].agg(lambda p: "malignant" if (p == "malignant").any() else "benign")
    train_cases, rest = train_test_split(
        cases.index, test_size=val_frac + test_frac, stratify=cases.values, random_state=seed
    )
    val_cases, test_cases = train_test_split(
        rest, test_size=test_frac / (val_frac + test_frac), stratify=cases.loc[rest].values, random_state=seed
    )
    split = pd.Series("train", index=meta.index)
    split[meta.Case.isin(val_cases)] = "val"
    split[meta.Case.isin(test_cases)] = "test"
    return split


def load_dataset(root="data/raw/BUSBRA", size=IMG_SIZE):
    """Return {split: (images, masks, meta_rows)} for train, val and test."""
    root = Path(root)
    meta = pd.read_csv(root / "bus_data.csv")
    meta["split"] = split_by_patient(meta)

    out = {}
    for name in ("train", "val", "test"):
        rows = meta[meta.split == name].reset_index(drop=True)
        images = np.stack([load_image(root / "Images" / f"{i}.png", size) for i in rows.ID])
        masks = np.stack(
            [load_mask(root / "Masks" / f"{i.replace('bus_', 'mask_')}.png", size) for i in rows.ID]
        )
        out[name] = (images, masks, rows)
    return out
