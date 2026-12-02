"""Causal filter chain and streaming features that match the device (plan Phase 2).

The filter is the one in ``semg-device/lib/emg_dsp/src/emg_dsp.h`` (also used by
``acquisition/emg_1khz``): high-pass 20 Hz -> notch 50 Hz (Q 5) -> low-pass 150 Hz,
all second-order RBJ biquads, transposed direct form II, run causally. The first
sample of each channel sets the high-pass to its steady state, as the firmware does.

Values are in normalised units: ADC counts minus mid-scale (2048), divided by 2048.
The golden test in ``tests/test_deployable.py`` checks this module against the C++
build of the header on the same recording.

Not in the firmware yet: the scalar Kalman step listed in the plan. It is not added
here until the decision on where it runs (device or host) is made.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.signal import sosfilt

ADC_MID = 2048.0
FS_DEFAULT = 1000
HIGHPASS_HZ = 20.0
NOTCH_HZ = 50.0
NOTCH_Q = 5.0
LOWPASS_HZ = 150.0
BUTTER_Q = 1.0 / math.sqrt(2.0)  # same constant as emg_dsp.h


def _biquad(b0, b1, b2, a0, a1, a2) -> np.ndarray:
    """One normalised section [b0 b1 b2 1 a1 a2] in scipy's sos layout."""
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _rbj(kind: str, fs: float, f0: float, q: float) -> np.ndarray:
    w = 2.0 * math.pi * f0 / fs
    c, al = math.cos(w), math.sin(w) / (2.0 * q)
    if kind == "lowpass":
        return _biquad((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al)
    if kind == "highpass":
        return _biquad((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al)
    if kind == "notch":
        return _biquad(1, -2 * c, 1, 1 + al, -2 * c, 1 - al)
    raise ValueError(kind)


def deployable_sos(fs: float = FS_DEFAULT) -> np.ndarray:
    """Sections in filter order: high-pass, notch, low-pass. Shape (3, 6)."""
    return np.vstack([
        _rbj("highpass", fs, HIGHPASS_HZ, BUTTER_Q),
        _rbj("notch", fs, NOTCH_HZ, NOTCH_Q),
        _rbj("lowpass", fs, LOWPASS_HZ, BUTTER_Q),
    ])


class DeployableFilter:
    """Causal filter for 6 channels, with state kept between calls (streaming).

    ``process`` on the whole recording gives the same output as calling it on
    chunks one after another.
    """

    def __init__(self, fs: float = FS_DEFAULT, n_channels: int = 6):
        self.sos = deployable_sos(fs)
        self.n_channels = n_channels
        self._zi: np.ndarray | None = None  # shape (3, n_channels, 2)

    def reset(self) -> None:
        self._zi = None

    def process(self, raw: np.ndarray) -> np.ndarray:
        """Filter raw ADC counts of shape (N, n_channels). Returns normalised units."""
        x = np.asarray(raw, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"expected (N, {self.n_channels}) array, got {x.shape}")
        if len(x) == 0:
            return np.zeros((0, self.n_channels))
        if self._zi is None:
            self._zi = np.zeros((3, self.n_channels, 2))
            # high-pass steady state for the first sample, as emg_dsp.h does
            b = self.sos[0]
            x0 = x[0]
            self._zi[0, :, 0] = -b[0] * x0
            self._zi[0, :, 1] = b[2] * x0
        y = x.copy()
        for c in range(self.n_channels):
            zc = self._zi[:, c, :]  # (3, 2) view, updated below
            for s in range(3):
                y[:, c], zf = sosfilt(self.sos[s:s + 1], y[:, c], zi=zc[s:s + 1].reshape(1, 2))
                zc[s] = zf.reshape(2)
        return y / ADC_MID


def filter_recording(raw: np.ndarray, fs: float = FS_DEFAULT) -> np.ndarray:
    """Filter one whole recording from a fresh state. Normalised units."""
    return DeployableFilter(fs, n_channels=np.asarray(raw).shape[1]).process(raw)


# ----------------------------------------------------------------- features

FEATURE_NAMES: Tuple[str, ...] = ("mav", "rms", "wl", "zc", "ssc")


@dataclass
class FeatureStream:
    """Streaming version of the features in ``emg_features.h``, for one channel."""

    zc_thr: float = 0.0
    ssc_thr: float = 0.0

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.sum_abs = 0.0
        self.sum_sq = 0.0
        self.wl = 0.0
        self.zc = 0
        self.ssc = 0
        self.prev = 0.0
        self.prev_d = 0.0
        self.prev_d_valid = False

    def push(self, x: float) -> None:
        x = float(x)
        self.sum_abs += abs(x)
        self.sum_sq += x * x
        if self.n >= 1:
            d = x - self.prev
            self.wl += abs(d)
            if self.prev * x < 0 and abs(d) >= self.zc_thr:
                self.zc += 1
            if self.prev_d_valid and self.prev_d * d < 0 and (
                    abs(d) >= self.ssc_thr or abs(self.prev_d) >= self.ssc_thr):
                self.ssc += 1
            self.prev_d = d
            self.prev_d_valid = True
        self.prev = x
        self.n += 1

    def features(self) -> np.ndarray:
        if self.n == 0:
            return np.zeros(5)
        return np.array([self.sum_abs / self.n, math.sqrt(self.sum_sq / self.n),
                         self.wl, float(self.zc), float(self.ssc)])


def window_features(y: np.ndarray, zc_thr: float = 0.0, ssc_thr: float = 0.0) -> np.ndarray:
    """Features of one channel window, computed with the streaming definition.

    Returns [mav, rms, wl, zc, ssc]. Same results as pushing ``y`` through FeatureStream.
    """
    s = FeatureStream(zc_thr, ssc_thr)
    for v in np.asarray(y, dtype=np.float64).ravel():
        s.push(v)
    return s.features()
