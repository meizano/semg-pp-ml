# TinyML export (Phase 3)

One command trains a tiny model on semg-acquisition data and writes the files the
nRF52840 needs.

```bash
semg export-tinyml --data-dir <csv folder> --model tiny_cnn --prep deployable --output outputs
```

`--prep deployable_kalman` adds the optional Kalman step (the chip must then enable it too).

## Path

PyTorch -> ONNX (opset 13, channel-first input) -> SavedModel (`onnx2tf`,
`tflite_backend="tf_converter"`) -> TFLite full int8, calibrated on 512 training windows.

The TFLite input is `(1, 200, 6)`: time first, then channels, the order of the firmware
ring buffer. The export refuses to run if the layout is different.

## Output folder

| File | Content |
|---|---|
| `model_data.h` | the int8 model as a byte array (`g_model_data`, `g_model_data_len`) |
| `preproc_params.h` | sample rate, window, biquads, Kalman setting, scaler mean and std, input and output quantisation, class names and key codes |
| `test_vectors.h` | up to 13 quantised test windows (one per class where possible) and the int8 model's expected outputs |
| `report.json`, `report.md` | float and int8 accuracy, gap, parameters, MACs, flash size |
| `<model>_<prep>_int8.tflite` | the model file |

Key codes follow `AGENTS.md`: P1-P9 -> `1`-`9`, P10 -> `Q`, P11 -> `0`, P12 -> `W`. Rest
maps to 0 (no key).

## Acceptance

The plan asks for int8 accuracy within 2 points of float on the held-out repetition. The
report prints `PASS` or `FAIL`, and the command exits 1 on `FAIL`.

## Not measured yet

- RAM arena: needs the on-device build.
- Flash use of the whole firmware: the sketch size is from `arduino-cli compile`.
- Accuracy on real recordings: the check above was run on synthetic data only.

## Tests

`tests/test_export_tinyml.py` runs the chain on a small synthetic folder. It checks the
files, the header lengths, the C literal format, and that the headers compile with g++.
