"""Build training data from a folder of semg-acquisition CSV files (plan Phase 1).

The result has the same keys the trainer already uses (``X_tr``, ``y_tr`` one-hot,
``X_te``, ``y_te``, ``le``, ``n_classes``, ``method``, ``preprocessing_result``), so the
NinaPro and acquisition sources share one training path.

Raw ADC windows by default. ``deployable=True`` applies the causal device filter
(plan Phase 2) to each session before windowing.
"""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
from sklearn.preprocessing import LabelEncoder

from ..config.models import AcquisitionSettings
from ..preprocessing.deployable import batch_features
from .acquisition_loader import AcquisitionConfig, fit_scaler, load_windows


def to_acquisition_config(settings: AcquisitionSettings) -> AcquisitionConfig:
    return AcquisitionConfig(
        fs=settings.fs,
        window_samples=settings.window_samples,
        step_samples=settings.step_samples,
        trim_ms=settings.trim_ms,
        drop_transitions=settings.drop_transitions,
        purity_threshold=settings.purity_threshold,
    )


def prepare_acquisition_dataset(folder: Union[str, Path], settings: AcquisitionSettings,
                                method: str = "raw", deployable: bool = False,
                                kalman=None, representation: str = "window") -> Dict[str, Any]:
    """Read, label and window the CSV folder, split by repetition, scale, one-hot encode.

    The held-out test set is one repetition of every gesture (all participants and
    sessions). Overlapping windows never cross the split, because the split is by
    repetition and each repetition is one trial in one session.
    """
    cfg = to_acquisition_config(settings)
    ws, mapping = load_windows(folder, cfg, deployable=deployable, kalman=kalman)
    if len(ws.y) == 0:
        raise ValueError(f"no usable windows in {folder} (check phases, trim_ms and purity_threshold)")

    reps = ws.meta["repetition"].to_numpy()
    valid = reps[reps >= 0]
    if valid.size == 0:
        raise ValueError(f"no repetitions found in {folder}")
    test_rep = settings.test_repetition if settings.test_repetition is not None else int(valid.max())
    test_mask = reps == test_rep
    train_mask = (reps >= 0) & ~test_mask
    if not test_mask.any() or not train_mask.any():
        raise ValueError(f"repetition {test_rep} cannot be held out: need at least two repetitions "
                         f"(available: {sorted(set(valid.tolist()))})")

    X_tr_raw, y_tr_raw = ws.X[train_mask], ws.y[train_mask]
    X_te_raw, y_te_raw = ws.X[test_mask], ws.y[test_mask]
    if representation == "features":
        # Model A input: 30 device features per window, computed before scaling.
        if not deployable:
            raise ValueError("feature input needs the deployable filter (normalised units)")
        X_tr_raw, X_te_raw = batch_features(X_tr_raw), batch_features(X_te_raw)
    elif representation != "window":
        raise ValueError(f"unknown representation: {representation}")

    scaler = fit_scaler(X_tr_raw)
    X_tr = scaler.apply(X_tr_raw).astype(np.float32)
    X_te = scaler.apply(X_te_raw).astype(np.float32)

    n_classes = len(mapping)
    names_by_index = [name for name, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    le = LabelEncoder()
    le.classes_ = np.array(names_by_index, dtype=object)  # index = class label

    return {
        "method": method,
        "X_tr": X_tr,
        "y_tr": np.eye(n_classes, dtype=np.float32)[y_tr_raw],
        "X_te": X_te,
        "y_te": np.eye(n_classes, dtype=np.float32)[y_te_raw],
        "le": le,
        "n_classes": n_classes,
        "mapping": mapping,
        "test_repetition": test_rep,
        "scaler": scaler,  # fit on training windows; the device needs its mean and std
        "preprocessing_result": SimpleNamespace(metrics={
            "n_train_windows": int(len(y_tr_raw)),
            "n_test_windows": int(len(y_te_raw)),
            "test_repetition": test_rep,
        }),
    }
