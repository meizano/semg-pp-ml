"""Phase 2: deployable (causal) filter and features, checked against the C++ firmware code.

The golden test compiles ``semg-device/tests/golden/golden_harness.cpp`` (which uses
``lib/emg_dsp/src/emg_dsp.h`` unchanged) with g++, runs it on the same recording, and
requires the filtered signal and the window features to match within 1e-4 in
normalised units. It is skipped when g++ or the semg-device folder is not present.
"""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from semg_pp_ml.preprocessing.deployable import (
    ADC_MID, DeployableFilter, FeatureStream, KalmanParams, filter_recording, window_features,
)

KALMAN = KalmanParams()

FS = 1000
TOL = 1e-4
DEVICE_DIR = Path(os.environ.get("SEMG_DEVICE_DIR", Path(__file__).resolve().parents[2] / "semg-device"))


def _recording(n=3000, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    base = ADC_MID + 900 * np.sin(2 * np.pi * 80 * t)[:, None] + 300 * np.sin(2 * np.pi * 50 * t)[:, None]
    raw = base + rng.normal(0, 40, size=(n, 6)) + 500 * rng.standard_normal((n, 6)) * (t[:, None] > 1)
    return np.clip(np.round(raw), 0, 4095).astype(np.uint16)


def _compile_harness(tmp_path: Path) -> Path:
    gxx = shutil.which("g++")
    src = DEVICE_DIR / "tests" / "golden" / "golden_harness.cpp"
    inc = DEVICE_DIR / "lib" / "emg_dsp" / "src"
    if gxx is None or not src.exists():
        pytest.skip("g++ or semg-device golden harness not available")
    exe = tmp_path / ("golden_harness.exe" if os.name == "nt" else "golden_harness")
    subprocess.run([gxx, "-std=c++11", "-O2", f"-I{inc}", str(src), "-o", str(exe)], check=True)
    return exe


def _run_harness(exe: Path, raw: np.ndarray, tmp_path: Path, window=200, step=100,
                 zc_thr=0.01, ssc_thr=0.01, kalman=None):
    raw_bin = tmp_path / "raw.bin"
    raw.astype("<u2").tofile(raw_bin)
    out_f, out_feat = tmp_path / "filtered.txt", tmp_path / "features.txt"
    args = [str(exe), str(raw_bin), str(out_f), str(out_feat), str(window), str(step),
            str(zc_thr), str(ssc_thr)]
    if kalman is not None:
        args += [str(kalman.q), str(kalman.r)]
    subprocess.run(args, check=True)
    filtered = np.loadtxt(out_f).reshape(len(raw), 6)
    feats = np.loadtxt(out_feat).reshape(-1, 6, 5)
    return filtered, feats


# ------------------------------------------------------------------ golden

@pytest.mark.parametrize("kalman", [None, KALMAN], ids=["no_kalman", "kalman"])
def test_filter_matches_cpp_firmware_code(tmp_path, kalman):
    exe = _compile_harness(tmp_path)
    raw = _recording()
    cpp, _ = _run_harness(exe, raw, tmp_path, kalman=kalman)
    py = filter_recording(raw, FS, kalman=kalman)
    err = np.max(np.abs(py - cpp))
    assert err < TOL, f"max filtered error {err:.3g}"


@pytest.mark.parametrize("kalman", [None, KALMAN], ids=["no_kalman", "kalman"])
def test_window_features_match_cpp_firmware_code(tmp_path, kalman):
    exe = _compile_harness(tmp_path)
    raw = _recording()
    cpp_filtered, cpp_feats = _run_harness(exe, raw, tmp_path, kalman=kalman)
    py = filter_recording(raw, FS, kalman=kalman)
    W, S = 200, 100
    starts = range(0, len(raw) - W + 1, S)
    assert len(starts) == len(cpp_feats)
    worst = 0.0
    for k, s in enumerate(starts):
        for c in range(6):
            f = window_features(py[s:s + W, c], zc_thr=0.01, ssc_thr=0.01)
            worst = max(worst, float(np.max(np.abs(f - cpp_feats[k, c]))))
    assert worst < TOL, f"max feature error {worst:.3g}"


# ------------------------------------------------------------ properties

def test_streaming_equals_batch():
    raw = _recording(n=1500)
    batch = filter_recording(raw, FS)
    f = DeployableFilter(FS)
    chunks = [f.process(raw[i:i + 137]) for i in range(0, len(raw), 137)]
    assert np.allclose(np.vstack(chunks), batch, atol=1e-12)


def test_kalman_streaming_equals_batch():
    raw = _recording(n=1500)
    batch = filter_recording(raw, FS, kalman=KALMAN)
    f = DeployableFilter(FS, kalman=KALMAN)
    chunks = [f.process(raw[i:i + 137]) for i in range(0, len(raw), 137)]
    assert np.allclose(np.vstack(chunks), batch, atol=1e-12)


def test_kalman_is_off_by_default():
    raw = _recording(n=800)
    assert np.array_equal(filter_recording(raw, FS), filter_recording(raw, FS, kalman=None))
    assert not np.allclose(filter_recording(raw, FS), filter_recording(raw, FS, kalman=KALMAN))


def test_kalman_smooths_white_noise():
    rng = np.random.default_rng(11)
    raw = np.clip(np.round(ADC_MID + rng.normal(0, 60, size=(4000, 6))), 0, 4095).astype(np.uint16)
    plain = filter_recording(raw, FS)[1000:]
    smooth = filter_recording(raw, FS, kalman=KALMAN)[1000:]
    assert np.std(smooth) < np.std(plain)


def test_filter_refuses_sample_rate_below_its_cutoffs():
    with pytest.raises(ValueError, match="sample rate"):
        DeployableFilter(200)  # the 150 Hz low-pass is above the 100 Hz Nyquist limit


def test_causal_output_does_not_depend_on_future_samples():
    raw = _recording(n=1200)
    full = filter_recording(raw, FS)
    cut = filter_recording(raw[:700], FS)
    assert np.allclose(full[:700], cut, atol=1e-12)


def test_no_start_up_transient_on_sensor_offset():
    raw = np.full((400, 6), 3350, dtype=np.uint16)  # ~1.65 V sensor offset, no EMG
    y = filter_recording(raw, FS)
    assert np.max(np.abs(y[50:])) < 1e-3


def test_notch_attenuates_mains_more_than_neighbours():
    n = 4000
    t = np.arange(n) / FS

    def amp(freq):
        x = ADC_MID + 500 * np.sin(2 * np.pi * freq * t)
        y = filter_recording(np.repeat(x[:, None], 6, axis=1), FS)[:, 0]
        return np.std(y[2000:])

    assert amp(50) < 0.3 * amp(35)
    assert amp(50) < 0.3 * amp(65)


def test_filter_rejects_wrong_shape():
    with pytest.raises(ValueError):
        DeployableFilter(FS).process(np.zeros((10, 4)))


def test_feature_stream_matches_hand_computation():
    x = np.array([0.1, -0.2, 0.3, -0.05, 0.0, 0.2])
    f = window_features(x, zc_thr=0.0, ssc_thr=0.0)
    d = np.diff(x)
    assert np.isclose(f[0], np.mean(np.abs(x)))
    assert np.isclose(f[1], np.sqrt(np.mean(x ** 2)))
    assert np.isclose(f[2], np.sum(np.abs(d)))
    zc = sum(1 for a, b in zip(x[:-1], x[1:]) if a * b < 0)
    ssc = sum(1 for a, b in zip(d[:-1], d[1:]) if a * b < 0)
    assert f[3] == zc and f[4] == ssc


def test_dead_zone_suppresses_small_crossings():
    x = np.array([0.001, -0.001, 0.001, -0.001])
    assert window_features(x, zc_thr=0.01)[3] == 0
    assert window_features(x, zc_thr=0.0)[3] == 3


def test_feature_stream_reset_clears_state():
    s = FeatureStream(0.0, 0.0)
    for v in [1.0, -1.0, 2.0]:
        s.push(v)
    s.reset()
    assert s.n == 0 and np.all(s.features() == 0)


def test_batch_features_match_streaming_features():
    from semg_pp_ml.preprocessing.deployable import batch_features, FEATURE_ZC_THR, FEATURE_SSC_THR
    rng = np.random.default_rng(3)
    X = rng.normal(0, 0.05, size=(4, 200, 6))
    X[1, 50:60] = 0.0  # a flat run
    fast = batch_features(X)
    for n in range(X.shape[0]):
        for c in range(6):
            slow = window_features(X[n, :, c], zc_thr=FEATURE_ZC_THR, ssc_thr=FEATURE_SSC_THR)
            assert np.allclose(fast[n, c * 5:(c + 1) * 5], slow, atol=1e-9)
