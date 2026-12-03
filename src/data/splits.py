import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold


def assert_independent(frame, column="split"):
    if frame.groupby("group_id")[column].nunique().gt(1).any():
        raise ValueError(f"Fuga de grupos en {column}")
    if "image_sha256" in frame and frame.groupby("image_sha256")[column].nunique().gt(1).any():
        raise ValueError(f"Fuga de duplicados en {column}")


def prepare(frame, seed=42):
    frame = frame.copy()
    frame["split"] = frame["split"].astype(object)
    good = frame[frame.valid.eq(True)].copy()
    if good.group_id.isna().any() or good.group_id.nunique() < 5:
        raise ValueError("Se requieren al menos cinco grupos válidos")
    # Deterministically choose the best concentration balance among seeded group splits.
    bins = [0, .2, .8, 1.5, 5, 20, 50, 100.00001]
    target = np.histogram(good.impurity_weight_pct, bins=bins)[0] / len(good)
    best = None
    for offset in range(20):
        splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed+offset)
        trval, te = next(splitter.split(good, groups=good.group_id))
        tv = good.iloc[trval]
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed+offset).split(tv, groups=tv.group_id))
        parts = {"train":tv.iloc[tr].index, "validation":tv.iloc[va].index, "test":good.iloc[te].index}
        score = sum(np.abs(np.histogram(good.loc[idx].impurity_weight_pct,bins=bins)[0]/len(idx)-target).sum() for idx in parts.values())
        if best is None or score < best[0]:
            best = score, parts
    for name, idx in best[1].items():
        frame.loc[idx, "split"] = name
    assert_independent(frame[frame.valid.eq(True)])
    training = frame[frame.split.eq("train") & frame.valid.eq(True)].copy()
    if training.group_id.nunique() < 3:
        raise ValueError("Training requiere tres grupos para OOF")
    training["fold"] = -1
    for fold, (_, held) in enumerate(GroupKFold(n_splits=3).split(training, groups=training.group_id)):
        training.iloc[held, training.columns.get_loc("fold")] = fold
    assert_independent(training, "fold")
    return frame, training[["sample_id", "group_id", "fold"]]
