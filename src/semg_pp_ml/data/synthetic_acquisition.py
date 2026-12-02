"""Synthetic semg-acquisition CSV files for testing the Phase 1 pipeline.

Writes files in the same column layout as semg-acquisition ``exportToCSV``, with
6 channels, 12 gestures (P1..P12) plus rest, one file per participant session.
The signal is a crude model (random per-gesture channel pattern, Hanning burst,
Gaussian noise). It tests code paths only, not signal realism.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Union

import numpy as np
import pandas as pd

from .acquisition_loader import RAW_COLS

N_GESTURES = 12
ADC_MID = 2048
ADC_MAX = 4095


def _segment_rows(fs, prep_ms, action_ms, rest_ms):
    """Phase timeline for one trial: list of (phase, n_samples)."""
    ms = lambda m: int(round(m * fs / 1000))
    return [("PREPARATION", ms(prep_ms)), ("ACTION", ms(action_ms)), ("REST", ms(rest_ms))]


def write_synthetic_dataset(
    folder: Union[str, Path],
    participants: int = 2,
    sessions: int = 2,
    blocks: int = 3,
    fs: int = 1000,
    prep_ms: int = 500,
    action_ms: int = 1500,
    rest_ms: int = 1000,
    transition_ms: int = 50,
    seed: int = 0,
) -> List[Path]:
    """Write ``P<pp>_S<s>.csv`` files into ``folder`` and return their paths.

    Each block runs the 12 gestures once in random order; each trial is
    PREPARATION -> ACTION (gesture) -> REST. Rest is the REST phase only.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base_gain = np.random.default_rng(seed).normal(size=(N_GESTURES, 6))
    written: List[Path] = []
    for p in range(1, participants + 1):
        person_gain = base_gain + 0.3 * np.random.default_rng(seed * 1000 + p).normal(size=(N_GESTURES, 6))
        for s in range(1, sessions + 1):
            rng = np.random.default_rng(seed * 100_000 + p * 100 + s)
            gain = person_gain * (1 + 0.1 * (s - 1)) + 0.05 * rng.normal(size=(N_GESTURES, 6))
            df = _session_frame(rng, gain, fs, blocks, prep_ms, action_ms, rest_ms, transition_ms)
            df["participant_name"] = f"Peserta {p}"
            df["participant_id"] = f"P{p:02d}"
            df["session_id"] = f"S{s}"
            df["waktu_sesi"] = "PAGI"
            df["timestamp_wib"] = ""
            df["timestamp_utc"] = ""
            path = folder / f"P{p:02d}_S{s}.csv"
            df.to_csv(path, index=False)
            written.append(path)
    return written


def _session_frame(rng, gain, fs, blocks, prep_ms, action_ms, rest_ms, transition_ms) -> pd.DataFrame:
    phases, genames, bursts, flags = [], [], [], []
    for _ in range(blocks):
        for g in rng.permutation(N_GESTURES):
            for phase, n in _segment_rows(fs, prep_ms, action_ms, rest_ms):
                phases += [phase] * n
                genames += [f"P{g + 1}"] * n
                env = np.zeros(n)
                if phase == "ACTION":
                    env = np.sin(np.pi * np.linspace(0, 1, n)) ** 2
                bursts.append(np.outer(env, gain[g]))
                flag = np.zeros(n, dtype=int)
                flag[: int(round(transition_ms * fs / 1000))] = 1
                flags.append(flag)
    phases = np.array(phases, dtype=object)
    N = len(phases)
    amp = 300.0
    carrier = rng.standard_normal((N, 6))
    burst = amp * np.vstack(bursts) * carrier
    noise = rng.normal(0.0, 12.0, size=(N, 6))
    raw = np.clip(np.round(ADC_MID + noise + burst), 0, ADC_MAX).astype(int)

    k = max(1, int(fs * 0.05))
    kernel = np.ones(k) / k
    centred = (raw - ADC_MID).astype(float) ** 2
    proc = np.column_stack([np.convolve(centred[:, c], kernel, mode="same") for c in range(6)])

    df = pd.DataFrame({
        "sample_index": np.arange(N),
        "elapsed_ms": np.round(np.arange(N) * 1000 / fs).astype(int),
        "phase": phases,
        "is_transition": np.concatenate(flags),
        "gesture": genames,
    })
    for c in range(6):
        df[RAW_COLS[c]] = raw[:, c]
    for c in range(6):
        df[f"proc_ch{c + 1}"] = np.round(proc[:, c], 3)
    return df
