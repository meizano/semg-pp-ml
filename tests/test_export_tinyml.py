"""Phase 3: tiny model export (PyTorch -> ONNX -> TFLite int8 -> device headers).

Runs the whole chain on a small synthetic acquisition folder with a short training run.
The int8 accuracy gap limit (2 points) is only checked by the real export, not here,
because 2 epochs on synthetic data is not a meaningful accuracy.
"""
import re

import numpy as np
import pytest

from semg_pp_ml.config.models import AcquisitionSettings, ExperimentConfig
from semg_pp_ml.data.synthetic_acquisition import write_synthetic_dataset
from semg_pp_ml.export.tinyml import KEY_FOR_GESTURE, export_tinyml

FS = 1000
SETTINGS = AcquisitionSettings(fs=FS, window_samples=200, step_samples=100, trim_ms=20,
                               purity_threshold=0.9)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    folder = tmp_path_factory.mktemp("acq_export")
    write_synthetic_dataset(folder, participants=2, sessions=2, blocks=2, fs=FS,
                            prep_ms=200, action_ms=400, rest_ms=300, transition_ms=0, seed=5)
    cfg = ExperimentConfig()
    cfg.dataset.source = "acquisition"
    cfg.dataset.root = folder
    cfg.dataset.acquisition = SETTINGS
    cfg.training.epochs = 2
    cfg.training.patience = 0
    cfg.training.batch_size = 32
    out = folder / "export"
    report = export_tinyml(cfg, "tiny_cnn", "deployable", out, n_test_vectors=5)
    return out, report


def test_writes_all_outputs(exported):
    out, _ = exported
    for name in ["model_data.h", "preproc_params.h", "test_vectors.h", "report.json", "report.md",
                 "tiny_cnn_deployable_int8.tflite"]:
        assert (out / name).exists(), name


def test_model_header_length_matches_tflite(exported):
    out, report = exported
    text = (out / "model_data.h").read_text()
    n = int(re.search(r"g_model_data_len = (\d+);", text).group(1))
    assert n == report["tflite_bytes"] == (out / "tiny_cnn_deployable_int8.tflite").stat().st_size


def test_preproc_header_has_device_constants(exported):
    out, _ = exported
    text = (out / "preproc_params.h").read_text()
    for token in ["WINDOW_SAMPLES  = 200", "NUM_CHANNELS    = 6", "NUM_CLASSES     = 13",
                  "SCALER_MEAN", "SCALER_STD", "INPUT_SCALE", "INPUT_ZERO_POINT", "KEY_FOR_CLASS",
                  "USE_KALMAN      = false"]:
        assert token in text, token


def test_key_map_matches_agents_contract():
    # AGENTS.md (semg-device): P1-P9 -> 1-9, P10 -> Q, P11 -> 0, P12 -> W
    assert KEY_FOR_GESTURE["P1"] == "1" and KEY_FOR_GESTURE["P9"] == "9"
    assert KEY_FOR_GESTURE["P10"] == "Q" and KEY_FOR_GESTURE["P11"] == "0"
    assert KEY_FOR_GESTURE["P12"] == "W"


def test_test_vectors_have_expected_shapes(exported):
    out, _ = exported
    text = (out / "test_vectors.h").read_text()
    assert "TV_COUNT = 5;" in text and "TV_WINDOW = 200;" in text and "TV_CHANNELS = 6;" in text


def test_float_literals_are_valid_c(exported):
    out, _ = exported
    text = (out / "preproc_params.h").read_text()
    # a bare integer with an f suffix ("1f") is not a C float literal; "1.0f" and "1e-05f" are
    assert not re.search(r"(?<![\w.+-])\d+f\b", text)


def test_headers_compile_as_cpp(exported, tmp_path):
    import shutil
    import subprocess
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    out, _ = exported
    src = tmp_path / "check.cpp"
    src.write_text('#include "model_data.h"\n#include "preproc_params.h"\n#include "test_vectors.h"\n'
                   "int main() { return g_model_data_len > 0 && TV_COUNT > 0 ? 0 : 1; }\n")
    subprocess.run([gxx, "-std=c++11", "-Wall", f"-I{out}", str(src), "-o", str(tmp_path / "check")],
                   check=True)
    assert subprocess.run([str(tmp_path / "check")]).returncode == 0


def test_report_is_consistent(exported):
    _, report = exported
    assert 0.0 <= report["accuracy_int8"] <= 1.0
    assert report["params"] > 0 and report["macs_per_window"] > 0
    assert report["device_input_shape"] == [200, 6]
    assert report["quant"]["input_scale"] > 0
    assert report["arena_bytes"].startswith("not measured")


@pytest.fixture(scope="module")
def exported_features(tmp_path_factory):
    folder = tmp_path_factory.mktemp("acq_export_feat")
    write_synthetic_dataset(folder, participants=2, sessions=2, blocks=2, fs=FS,
                            prep_ms=200, action_ms=400, rest_ms=300, transition_ms=0, seed=6)
    cfg = ExperimentConfig()
    cfg.dataset.source = "acquisition"
    cfg.dataset.root = folder
    cfg.dataset.acquisition = SETTINGS
    cfg.training.epochs = 2
    cfg.training.patience = 0
    out = folder / "export"
    report = export_tinyml(cfg, "tiny_feature_mlp", "deployable", out, n_test_vectors=5)
    return out, report


def test_feature_model_exports_30_inputs(exported_features):
    out, report = exported_features
    assert report["input"] == "features" and report["device_input_shape"] == [30]
    pre = (out / "preproc_params.h").read_text()
    assert "INPUT_IS_FEATURES = true" in pre and "NUM_INPUTS      = 30" in pre
    tv = (out / "test_vectors.h").read_text()
    assert "TV_INPUTS = 30;" in tv and "TV_INPUT[TV_COUNT][TV_INPUTS]" in tv
    assert report["params"] == 30 * 32 + 32 + 32 * 16 + 16 + 16 * 13 + 13


def test_feature_model_headers_compile_as_cpp(exported_features, tmp_path):
    import shutil
    import subprocess
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    out, _ = exported_features
    src = tmp_path / "check.cpp"
    src.write_text('#include "model_data.h"\n#include "preproc_params.h"\n#include "test_vectors.h"\n'
                   "int main() { return g_model_data_len > 0 && TV_INPUTS == 30 ? 0 : 1; }\n")
    subprocess.run([gxx, "-std=c++11", "-Wall", f"-I{out}", str(src), "-o", str(tmp_path / "check")],
                   check=True)
    assert subprocess.run([str(tmp_path / "check")]).returncode == 0
