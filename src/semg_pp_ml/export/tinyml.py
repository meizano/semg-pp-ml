"""Export a trained tiny model to TFLite int8 and C headers for the nRF52840 (plan Phase 3).

Two inputs, chosen by model type:

- ``tiny_cnn`` (Model B): the scaled filtered window, (WINDOW, CHANNELS), time first.
- ``tiny_feature_mlp`` (Model A): 30 features per window (MAV, RMS, WL, ZC, SSC for each
  channel, channel-major), scaled per feature. The device computes these features.

Path: PyTorch -> ONNX (opset 13) -> TensorFlow SavedModel (onnx2tf) -> TFLite full int8,
calibrated on training windows. One call writes this folder:

  model_data.h        the int8 TFLite model as a byte array
  preproc_params.h    biquads, Kalman setting, input type, scaler, quantisation, class -> key
  test_vectors.h      quantised inputs with the int8 model's expected outputs
  report.json         accuracy (float vs int8), size, MACs, parameter count
  report.md           the same report, readable
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from ..models.registry import build_model, merge_hyperparameters
from ..preprocessing.deployable import (
    FEATURE_SSC_THR, FEATURE_ZC_THR, KalmanParams, deployable_sos,
)
from ..data.acquisition_dataset import prepare_acquisition_dataset

# Gesture -> key, as in AGENTS.md (semg-device): P1-P9 -> 1-9, P10 -> Q, P11 -> 0, P12 -> W.
KEY_FOR_GESTURE = {**{f"P{i}": str(i) for i in range(1, 10)}, "P10": "Q", "P11": "0", "P12": "W"}
REST = "rest"
MAX_INT8_GAP_PCT = 2.0  # done-when: int8 accuracy within 2 percentage points of float
FEATURE_MODEL = "tiny_feature_mlp"
N_FEATURES_PER_CHANNEL = 5


def representation_for(model_type: str) -> str:
    return "features" if model_type == FEATURE_MODEL else "window"


class _ExportNet(torch.nn.Module):
    """Wraps the trained network so the exported graph returns softmax probabilities."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=1)


def _device_dummy(device_shape, representation: str) -> torch.Tensor:
    """ONNX input: channel-first windows (1, C, T) or a feature vector (1, F)."""
    if representation == "features":
        return torch.zeros((1, device_shape[0]), dtype=torch.float32)
    window, channels = device_shape
    return torch.zeros((1, channels, window), dtype=torch.float32)


def _prepare(config, prep_method: str, representation: str) -> Dict[str, Any]:
    deployable = prep_method in ("deployable", "deployable_kalman")
    if representation == "features" and not deployable:
        raise ValueError("tiny_feature_mlp needs a deployable prep (deployable or deployable_kalman)")
    if prep_method not in ("raw", "deployable", "deployable_kalman"):
        raise ValueError(f"export supports raw, deployable or deployable_kalman, not {prep_method}")
    return prepare_acquisition_dataset(
        config.dataset.root, config.dataset.acquisition, method=prep_method,
        deployable=deployable, kalman=KalmanParams() if prep_method == "deployable_kalman" else None,
        representation=representation)


def train_model(config, model_type: str, prep_data: Dict[str, Any]):
    """Train with the same settings the experiment runner uses."""
    input_shape = tuple(prep_data["X_tr"].shape[1:])
    params = merge_hyperparameters(model_type, config.model.model_dump())
    model = build_model(model_type, input_shape, prep_data["n_classes"], config.training.lr, params)
    model.fit(prep_data["X_tr"], prep_data["y_tr"],
              validation_split=config.training.validation_split,
              epochs=config.training.epochs, batch_size=config.training.batch_size,
              verbose=1, patience=config.training.patience)
    return model


def export_onnx(net: torch.nn.Module, device_shape, representation: str, path: Path) -> None:
    net = net.to("cpu").eval()
    dummy = _device_dummy(device_shape, representation)
    torch.onnx.export(_ExportNet(net), dummy, str(path), opset_version=13, dynamo=False,
                      input_names=["input"], output_names=["output"])


def to_tflite_int8(onnx_path: Path, work_dir: Path, calib: np.ndarray) -> bytes:
    """ONNX -> SavedModel (onnx2tf) -> TFLite with int8 input and output."""
    import onnx2tf
    import tensorflow as tf

    sm_dir = work_dir / "saved_model"
    # tf_converter writes a SavedModel that the TFLite converter below can quantise.
    # (The default flatbuffer backend only writes float TFLite files.)
    onnx2tf.convert(input_onnx_file_path=str(onnx_path), output_folder_path=str(sm_dir),
                    non_verbose=True, tflite_backend="tf_converter")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative():
        for i in range(len(calib)):
            yield [calib[i:i + 1].astype(np.float32)]

    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def run_int8(tflite_bytes: bytes, X: np.ndarray):
    """Run the int8 model on scaled inputs. Returns probabilities, the int8 inputs and quant."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    if tuple(inp["shape"][1:]) != tuple(X.shape[1:]):
        raise ValueError(f"TFLite input {tuple(inp['shape'])} does not match inputs {X.shape}; "
                         "the device layout would be wrong")
    s_in, z_in = inp["quantization"]
    s_out, z_out = out["quantization"]
    n_out = int(out["shape"][-1])
    probs = np.zeros((len(X), n_out), dtype=np.float64)
    q_inputs = np.zeros((len(X),) + tuple(X.shape[1:]), dtype=np.int8)
    for i in range(len(X)):
        q = np.clip(np.round(X[i:i + 1] / s_in) + z_in, -128, 127).astype(np.int8)
        q_inputs[i] = q[0]
        interp.set_tensor(inp["index"], q)
        interp.invoke()
        o = interp.get_tensor(out["index"])[0].astype(np.int32)
        probs[i] = (o - z_out) * s_out
    return probs, q_inputs, (float(s_in), int(z_in), float(s_out), int(z_out))


def count_macs(net: torch.nn.Module, device_shape, representation: str) -> int:
    from torch.utils.flop_counter import FlopCounterMode

    net = net.to("cpu").eval()
    dummy = _device_dummy(device_shape, representation)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            net(dummy)
    return int(fc.get_total_flops() // 2)  # FLOPs count multiply and add separately


# ------------------------------------------------------------------ headers

def _cf(value) -> str:
    """A C float literal: always has a decimal point or exponent, so 1 becomes 1.0f."""
    s = "%.9g" % float(value)
    if not any(ch in s for ch in ".en"):
        s += ".0"
    return s + "f"


def _floats(values) -> str:
    return ", ".join(_cf(v) for v in np.ravel(values))


def write_model_header(path: Path, tflite_bytes: bytes) -> None:
    body = ",".join(str(b) for b in tflite_bytes)
    lines = [
        "// model_data.h -- generated by semg-pp-ml export-tinyml. Do not edit by hand.",
        "#pragma once",
        "#include <stdint.h>",
        "alignas(16) const unsigned char g_model_data[] = {",
        "  " + body,
        "};",
        f"const unsigned int g_model_data_len = {len(tflite_bytes)};",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_preproc_header(path: Path, *, fs: int, window: int, step: int, n_channels: int,
                         class_names, scaler, representation: str, use_kalman: bool,
                         kalman, quant) -> None:
    sos = deployable_sos(fs)
    keys = ", ".join("0" if n == REST else str(ord(KEY_FOR_GESTURE[n])) for n in class_names)
    s_in, z_in, s_out, z_out = quant
    features = representation == "features"
    n_inputs = len(scaler.mean)
    lines = [
        "// preproc_params.h -- generated by semg-pp-ml export-tinyml. Do not edit by hand.",
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"static const float  EMG_FS          = {_cf(fs)};",
        f"static const int    WINDOW_SAMPLES  = {window};",
        f"static const int    STEP_SAMPLES    = {step};",
        f"static const int    NUM_CHANNELS    = {n_channels};",
        f"static const int    NUM_CLASSES     = {len(class_names)};",
        "",
        "// Band-pass biquads in scipy sos order [b0 b1 b2 1 a1 a2]: high-pass, notch, low-pass.",
        f"static const float  BIQUAD_SOS[3][6] = {{ {', '.join('{' + _floats(r) + '}' for r in sos)} }};",
        "",
        f"static const bool   USE_KALMAN      = {'true' if use_kalman else 'false'};",
        f"static const float  KALMAN_Q        = {_cf(kalman.q)};",
        f"static const float  KALMAN_R        = {_cf(kalman.r)};",
        "",
        "// Model input. If INPUT_IS_FEATURES is false, the model takes the window (time order,",
        "// NUM_CHANNELS per sample) and SCALER_* is per channel. If true, the device computes",
        "// NUM_INPUTS features per window (channel-major: MAV, RMS, WL, ZC, SSC for each channel),",
        "// and SCALER_* is per feature.",
        f"static const bool   INPUT_IS_FEATURES = {'true' if features else 'false'};",
        f"static const int    NUM_INPUTS      = {n_inputs};",
        f"static const float  FEATURE_ZC_THR  = {_cf(FEATURE_ZC_THR)};",
        f"static const float  FEATURE_SSC_THR = {_cf(FEATURE_SSC_THR)};",
        "",
        "// Scaler fit on the training data (normalised units): (x - mean) / std.",
        f"static const float  SCALER_MEAN[NUM_INPUTS] = {{ {_floats(scaler.mean)} }};",
        f"static const float  SCALER_STD[NUM_INPUTS]  = {{ {_floats(scaler.std)} }};",
        "",
        "// Model input and output quantisation (TFLite int8).",
        f"static const float  INPUT_SCALE      = {_cf(s_in)};",
        f"static const int    INPUT_ZERO_POINT = {z_in};",
        f"static const float  OUTPUT_SCALE     = {_cf(s_out)};",
        f"static const int    OUTPUT_ZERO_POINT = {z_out};",
        "",
        "// Class index -> class name, and -> key code (0 = no key, rest).",
        "static const char* const CLASS_NAMES[NUM_CLASSES] = { "
        + ", ".join(f'"{n}"' for n in class_names) + " };",
        f"static const uint8_t KEY_FOR_CLASS[NUM_CLASSES] = {{ {keys} }};",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_test_vectors(path: Path, q_inputs: np.ndarray, q_outputs: np.ndarray,
                       labels: np.ndarray, n_classes: int) -> None:
    k = q_inputs.shape[0]
    lines = [
        "// test_vectors.h -- generated by semg-pp-ml export-tinyml. Do not edit by hand.",
        "// Quantised model inputs and the int8 model's outputs. The chip should reproduce the",
        "// outputs exactly from the same inputs.",
        "#pragma once",
        "#include <stdint.h>",
        f"static const int TV_COUNT = {k};",
        f"static const int TV_CLASSES = {n_classes};",
    ]
    if q_inputs.ndim == 3:
        _, t, c = q_inputs.shape
        lines += [f"static const int TV_WINDOW = {t};", f"static const int TV_CHANNELS = {c};",
                  "static const int8_t TV_INPUT[TV_COUNT][TV_WINDOW][TV_CHANNELS] = {"]
        for win in q_inputs:
            lines.append("  {" + ",".join("{" + ",".join(str(int(v)) for v in row) + "}" for row in win) + "},")
    else:
        n = q_inputs.shape[1]
        lines += [f"static const int TV_INPUTS = {n};",
                  "static const int8_t TV_INPUT[TV_COUNT][TV_INPUTS] = {"]
        for row in q_inputs:
            lines.append("  {" + ",".join(str(int(v)) for v in row) + "},")
    lines.append("};")
    lines.append("static const int8_t TV_OUTPUT[TV_COUNT][TV_CLASSES] = {")
    for row in q_outputs:
        lines.append("  {" + ",".join(str(int(v)) for v in row) + "},")
    lines.append("};")
    lines.append("static const int TV_LABEL[TV_COUNT] = {" + ",".join(str(int(v)) for v in labels) + "};")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main flow

def _test_vector_indices(y_true: np.ndarray, n_classes: int, limit: int) -> np.ndarray:
    """One test window per class where possible, then fill up to ``limit``."""
    picked = []
    for c in range(n_classes):
        idx = np.where(y_true == c)[0]
        if len(idx):
            picked.append(int(idx[0]))
    seen = set(picked)
    rest = [i for i in range(len(y_true)) if i not in seen]
    return np.array((picked + rest)[:limit], dtype=int)


def export_tinyml(config, model_type: str, prep_method: str, output_dir: Path,
                  n_calibration: int = 512, n_test_vectors: int = 13) -> Dict[str, Any]:
    """Train ``model_type`` on acquisition data, export it, and write headers and a report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    work = output_dir / "work"
    work.mkdir(exist_ok=True)

    representation = representation_for(model_type)
    prep = _prepare(config, prep_method, representation)
    model = train_model(config, model_type, prep)
    X_tr, X_te = prep["X_tr"], prep["X_te"]
    y_te = np.argmax(prep["y_te"], axis=1)
    class_names = list(prep["le"].classes_)
    device_shape = tuple(X_tr.shape[1:])  # (WINDOW, CHANNELS) or (FEATURES,)

    # float reference on the test split
    probs_float = model.predict_proba(X_te)
    pred_float = np.argmax(probs_float, axis=1)
    acc_float = float(np.mean(pred_float == y_te))

    # ONNX -> TFLite int8, calibrated on a subset of training inputs
    rng = np.random.default_rng(0)
    calib_idx = rng.choice(len(X_tr), size=min(n_calibration, len(X_tr)), replace=False)
    onnx_path = work / f"{model_type}.onnx"
    export_onnx(model.net, device_shape, representation, onnx_path)
    tflite_bytes = to_tflite_int8(onnx_path, work, X_tr[calib_idx])
    (output_dir / f"{model_type}_{prep_method}_int8.tflite").write_bytes(tflite_bytes)

    # int8 accuracy on the same test split
    probs_int8, q_inputs, quant = run_int8(tflite_bytes, X_te)
    pred_int8 = np.argmax(probs_int8, axis=1)
    acc_int8 = float(np.mean(pred_int8 == y_te))
    gap_pct = (acc_float - acc_int8) * 100.0
    agreement = float(np.mean(pred_int8 == pred_float))

    # headers
    write_model_header(output_dir / "model_data.h", tflite_bytes)
    fs = config.dataset.acquisition.fs
    n_channels = 6
    write_preproc_header(
        output_dir / "preproc_params.h", fs=fs,
        window=config.dataset.acquisition.window_samples,
        step=config.dataset.acquisition.step_samples, n_channels=n_channels,
        class_names=class_names, scaler=prep["scaler"], representation=representation,
        use_kalman=prep_method == "deployable_kalman", kalman=KalmanParams(), quant=quant)
    tv_idx = _test_vector_indices(y_te, len(class_names), n_test_vectors)
    tv_out = np.clip(np.round(probs_int8[tv_idx] / quant[2]) + quant[3], -128, 127)
    write_test_vectors(output_dir / "test_vectors.h", q_inputs[tv_idx], tv_out, y_te[tv_idx],
                       len(class_names))

    # report
    n_params = int(sum(p.numel() for p in model.net.parameters()))
    report = {
        "model_type": model_type,
        "prep_method": prep_method,
        "input": representation,
        "device_input_shape": list(device_shape),
        "n_classes": len(class_names),
        "test_repetition": int(prep["test_repetition"]),
        "n_test_windows": int(len(y_te)),
        "accuracy_float": round(acc_float, 4),
        "accuracy_int8": round(acc_int8, 4),
        "accuracy_gap_pct_points": round(gap_pct, 2),
        "within_2pct": bool(gap_pct <= MAX_INT8_GAP_PCT),
        "float_int8_prediction_agreement": round(agreement, 4),
        "params": n_params,
        "macs_per_window": count_macs(model.net, device_shape, representation),
        "tflite_bytes": len(tflite_bytes),
        "arena_bytes": "not measured (needs the on-device build)",
        "quant": {"input_scale": quant[0], "input_zero_point": quant[1],
                  "output_scale": quant[2], "output_zero_point": quant[3]},
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "report.md").write_text(_report_md(report), encoding="utf-8")
    return report


def _report_md(r: Dict[str, Any]) -> str:
    verdict = "PASS" if r["within_2pct"] else "FAIL"
    shape = " x ".join(str(d) for d in r["device_input_shape"])
    what = ("30 features per window" if r["input"] == "features"
            else f"window {shape} (samples x channels)")
    return "\n".join([
        f"# Tiny model export: {r['model_type']} ({r['prep_method']})",
        "",
        f"- Input: {what}, {r['n_classes']} classes",
        f"- Held-out repetition {r['test_repetition']}, {r['n_test_windows']} windows",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy, float | {r['accuracy_float'] * 100:.2f}% |",
        f"| Accuracy, int8 | {r['accuracy_int8'] * 100:.2f}% |",
        f"| Gap | {r['accuracy_gap_pct_points']:.2f} points ({verdict}, limit 2) |",
        f"| Float and int8 predictions agree | {r['float_int8_prediction_agreement'] * 100:.2f}% |",
        f"| Parameters | {r['params']} |",
        f"| MACs per window | {r['macs_per_window']} |",
        f"| TFLite size (flash, model array) | {r['tflite_bytes']} bytes |",
        f"| Arena (RAM) | {r['arena_bytes']} |",
        "",
    ])
