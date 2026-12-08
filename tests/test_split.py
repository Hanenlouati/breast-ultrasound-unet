"""The patient-level split is what keeps the test score honest: no patient in two splits."""
import numpy as np
import pandas as pd

from busbra.data import split_by_patient


def fake_metadata(n_patients=200, seed=0):
    """Most patients have two images (left/right), like BUS-BRA."""
    rng = np.random.default_rng(seed)
    rows = []
    for case in range(n_patients):
        pathology = "malignant" if rng.random() < 0.3 else "benign"
        for side in ("l", "r")[: rng.integers(1, 3)]:
            rows.append({"ID": f"bus_{case:04d}-{side}", "Case": case, "Pathology": pathology})
    return pd.DataFrame(rows)


def test_no_patient_in_two_splits():
    meta = fake_metadata()
    meta["split"] = split_by_patient(meta)
    splits_per_patient = meta.groupby("Case")["split"].nunique()
    assert (splits_per_patient == 1).all()


def test_every_image_is_assigned():
    meta = fake_metadata()
    split = split_by_patient(meta)
    assert set(split.unique()) == {"train", "val", "test"}
    assert len(split) == len(meta)


def test_split_sizes_are_close_to_70_15_15():
    meta = fake_metadata(n_patients=400)
    meta["split"] = split_by_patient(meta)
    share = meta.groupby("split")["Case"].nunique() / meta.Case.nunique()
    assert abs(share["train"] - 0.70) < 0.02
    assert abs(share["val"] - 0.15) < 0.02
    assert abs(share["test"] - 0.15) < 0.02


def test_both_pathologies_in_test_set():
    meta = fake_metadata()
    meta["split"] = split_by_patient(meta)
    assert set(meta[meta.split == "test"].Pathology) == {"benign", "malignant"}


def test_split_is_reproducible():
    meta = fake_metadata()
    assert split_by_patient(meta).equals(split_by_patient(meta))
