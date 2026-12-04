"""Loader for semg-acquisition CSV exports (plan Phase 1).

One CSV per session, as written by semg-acquisition ``exportToCSV``:
``sample_index, elapsed_ms, phase, is_transition, gesture, raw_ch1..raw_ch6,
proc_ch1..proc_ch6, participant_name, participant_id, session_id, ...``

Labelling uses the phase column:
- ACTION rows get the trial's gesture label (trimmed at both ends by ``trim_ms``);
- REST rows get the rest class 0 (trimmed at both ends by ``trim_ms``);
- PREPARATION rows and rows flagged ``is_transition`` are ignored by default.

A trial starts at each PREPARATION run. A repetition is the k-th occurrence of
a gesture within one session file.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .gesture_codes import to_gesture_code
import numpy as np
import pandas as pd

REST = "rest"
REST_LABEL = 0
IGNORE = -1
PHASE_PREP = "PREPARATION"
PHASE_ACTION = "ACTION"
PHASE_REST = "REST"
RAW_COLS = [f"raw_ch{i}" for i in range(1, 7)]
REQUIRED_COLS = ["sample_index", "phase", "is_transition", "gesture", *RAW_COLS]


@dataclass(frozen=True)
class AcquisitionConfig:
    fs: int = 1000
    window_samples: int = 200       # 200 ms at 1000 Hz (plan: window 200 ms)
    step_samples: int = 100         # 100 ms step
    trim_ms: int = 100              # onset/offset trimming of each phase run
    drop_transitions: bool = True   # drop rows flagged by the transition guard
    purity_threshold: float = 0.9   # fraction of a window that must share one label

    @property
    def trim_samples(self) -> int:
        return int(round(self.trim_ms * self.fs / 1000))


@dataclass
class WindowSet:
    X: np.ndarray        # (n_windows, window_samples, 6), raw ADC values
    y: np.ndarray        # (n_windows,) int labels, 0 = rest, 1..K = gestures
    meta: pd.DataFrame   # participant_id, session_id, trial, repetition, y, start_sample


def read_session_csv(path: Union[str, Path]) -> pd.DataFrame:
    """Read one semg-acquisition CSV and sort it by sample index."""
    path = Path(path)
    df = pd.read_csv(path, dtype={"participant_id": str, "session_id": str,
                                  "gesture": str, "phase": str})
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for col in ("participant_id", "session_id"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
        df.loc[df[col] == "", col] = path.stem
    df["gesture"] = df["gesture"].fillna("").astype(str).map(to_gesture_code)
    df["phase"] = df["phase"].astype(str).str.upper()
    df["is_transition"] = df["is_transition"].fillna(0).astype(int)
    return df.sort_values("sample_index", kind="stable").reset_index(drop=True)


def read_dataset(folder: Union[str, Path]) -> pd.DataFrame:
    """Read every ``*.csv`` session file in a folder into one table."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {folder}")
    return pd.concat([read_session_csv(f) for f in files], ignore_index=True)


def _runs(phase: np.ndarray) -> Iterator[Tuple[int, int, str]]:
    """Yield (start, end, phase) for each run of equal phase values."""
    start = 0
    for i in range(1, len(phase) + 1):
        if i == len(phase) or phase[i] != phase[start]:
            yield start, i, phase[start]
            start = i


def label_samples(df: pd.DataFrame, cfg: AcquisitionConfig) -> pd.DataFrame:
    """Add ``trial``, ``repetition``, ``name`` (gesture name, REST or None) and ``keep``."""
    k = cfg.trim_samples
    parts = []
    for (_, _), g in df.groupby(["participant_id", "session_id"], sort=False):
        g = g.sort_values("sample_index").reset_index(drop=True)
        phase = g["phase"].to_numpy()
        n = len(g)

        trial = np.full(n, -1, dtype=int)
        t, prev = -1, None
        for i, p in enumerate(phase):
            if p == PHASE_PREP and prev != PHASE_PREP:
                t += 1
            trial[i] = t
            prev = p

        trial_gesture: Dict[int, Optional[str]] = {}
        for tid in np.unique(trial[trial >= 0]):
            names = g.loc[(trial == tid) & (phase == PHASE_ACTION), "gesture"]
            names = names[names != ""]
            trial_gesture[int(tid)] = names.mode().iat[0] if len(names) else None

        # repetition = k-th occurrence of the gesture in this session
        seen: Dict[str, int] = {}
        repetition_of_trial: Dict[int, int] = {}
        for tid in sorted(trial_gesture):
            gname = trial_gesture[tid]
            if gname is None:
                repetition_of_trial[tid] = -1
                continue
            seen[gname] = seen.get(gname, 0) + 1
            repetition_of_trial[tid] = seen[gname]

        name = np.full(n, None, dtype=object)
        keep = np.zeros(n, dtype=bool)
        for start, end, p in _runs(phase):
            if p == PHASE_PREP or trial[start] < 0:
                continue
            a, b = start + k, end - k
            if b <= a:
                continue
            if p == PHASE_ACTION:
                gname = trial_gesture.get(int(trial[start]))
                if gname is None:
                    continue
                name[a:b] = gname
            elif p == PHASE_REST:
                name[a:b] = REST
            else:
                continue
            keep[a:b] = True

        if cfg.drop_transitions:
            keep &= g["is_transition"].to_numpy() == 0

        g = g.assign(
            trial=trial,
            repetition=[repetition_of_trial.get(int(t), -1) for t in trial],
            name=name,
            keep=keep,
        )
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def to_int_labels(labelled: pd.DataFrame,
                  gesture_order: Optional[Sequence[str]] = None) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Map names to ints: REST -> 0, gestures -> 1..K. Ignored rows get -1.

    Gestures are numbered in natural order (P1, P2, ..., P10, P11, P12) unless
    ``gesture_order`` is given.
    """
    if gesture_order is None:
        names = {n for n in labelled.loc[labelled["keep"], "name"] if isinstance(n, str)}
        gesture_order = sorted((n for n in names if n != REST), key=_natural_key)
    mapping: Dict[str, int] = {REST: REST_LABEL}
    mapping.update({gname: i + 1 for i, gname in enumerate(gesture_order)})
    y = np.array([mapping.get(n, IGNORE) if isinstance(n, str) else IGNORE
                  for n in labelled["name"]], dtype=int)
    y = np.where(labelled["keep"].to_numpy(), y, IGNORE)
    return labelled.assign(y=y), mapping


def make_windows(labelled: pd.DataFrame, cfg: AcquisitionConfig) -> WindowSet:
    """Sliding windows inside each trial, labelled by majority with a purity filter."""
    W, S = cfg.window_samples, cfg.step_samples
    Xs: List[np.ndarray] = []
    ys: List[int] = []
    metas: List[tuple] = []
    for (pid, sid, tid), g in labelled.groupby(["participant_id", "session_id", "trial"], sort=False):
        if tid < 0:
            continue
        g = g.sort_values("sample_index").reset_index(drop=True)
        y = g["y"].to_numpy()
        raw = g[RAW_COLS].to_numpy(dtype=np.float32)
        rep = int(g["repetition"].iat[0])
        for s0 in range(0, len(g) - W + 1, S):
            vals, counts = np.unique(y[s0:s0 + W], return_counts=True)
            j = int(np.argmax(counts))
            maj = int(vals[j])
            if maj == IGNORE or counts[j] / W < cfg.purity_threshold:
                continue
            Xs.append(raw[s0:s0 + W])
            ys.append(maj)
            metas.append((pid, sid, int(tid), rep, maj, int(g["sample_index"].iat[s0])))
    meta = pd.DataFrame(metas, columns=["participant_id", "session_id", "trial",
                                        "repetition", "y", "start_sample"])
    X = np.stack(Xs) if Xs else np.zeros((0, W, len(RAW_COLS)), dtype=np.float32)
    return WindowSet(X=X, y=np.asarray(ys, dtype=int), meta=meta)


def apply_deployable_filter(df: pd.DataFrame, fs: int, kalman=None) -> pd.DataFrame:
    """Replace raw ADC columns with the causal device filter output (normalised units).

    Each session file is one continuous stream, so it is filtered from a fresh state
    per file, the same way the firmware starts after a reset. ``kalman`` (a
    ``KalmanParams``) adds the optional Kalman step.
    """
    from ..preprocessing.deployable import DeployableFilter

    out = df.copy()
    out[RAW_COLS] = out[RAW_COLS].astype(np.float64)
    for _, idx in out.groupby(["participant_id", "session_id"], sort=False).groups.items():
        rows = out.loc[idx].sort_values("sample_index")
        out.loc[rows.index, RAW_COLS] = DeployableFilter(fs, kalman=kalman).process(rows[RAW_COLS].to_numpy())
    return out


def load_windows(folder: Union[str, Path], cfg: AcquisitionConfig,
                 gesture_order: Optional[Sequence[str]] = None,
                 deployable: bool = False, kalman=None) -> Tuple[WindowSet, Dict[str, int]]:
    """Read, label and window a folder of semg-acquisition CSV files.

    ``deployable=True`` runs the causal device filter on each session first (with the
    Kalman step when ``kalman`` is given).
    """
    df = read_dataset(folder)
    if deployable:
        df = apply_deployable_filter(df, cfg.fs, kalman=kalman)
    labelled = label_samples(df, cfg)
    labelled, mapping = to_int_labels(labelled, gesture_order)
    return make_windows(labelled, cfg), mapping


def make_splits(meta: pd.DataFrame, scheme: str) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Return (name, train_idx, test_idx) folds over window indices.

    - ``repetition``: leave one repetition out (all participants and sessions).
    - ``cross_subject``: leave one participant out.
    - ``cross_session``: per participant, first session trains, second tests.
    """
    folds: List[Tuple[str, np.ndarray, np.ndarray]] = []
    if scheme == "repetition":
        rep = meta["repetition"].to_numpy()
        for r in sorted(set(rep[rep >= 0].tolist())):
            test = rep == r
            folds.append((f"rep{r}", np.where(~test & (rep >= 0))[0], np.where(test)[0]))
    elif scheme == "cross_subject":
        pid = meta["participant_id"].to_numpy()
        for p in sorted(set(pid.tolist())):
            test = pid == p
            folds.append((f"subject_{p}", np.where(~test)[0], np.where(test)[0]))
    elif scheme == "cross_session":
        for p, sub in meta.groupby("participant_id"):
            sessions = sorted(sub["session_id"].unique())
            if len(sessions) < 2:
                continue
            tr = sub.index[sub["session_id"] == sessions[0]].to_numpy()
            te = sub.index[sub["session_id"] == sessions[1]].to_numpy()
            folds.append((f"{p}:{sessions[0]}->{sessions[1]}", tr, te))
    else:
        raise ValueError(f"unknown split scheme: {scheme}")
    return folds


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray  # (channels,)
    std: np.ndarray   # (channels,)

    def apply(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


def fit_scaler(X_train: np.ndarray) -> Scaler:
    """Per-channel mean and std from the training windows only."""
    flat = X_train.reshape(-1, X_train.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std == 0] = 1.0
    return Scaler(mean=mean, std=std)
