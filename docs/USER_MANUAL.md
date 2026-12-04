# User manual: semg-pp-ml

Bahasa Indonesia: [MANUAL_PENGGUNA.md](MANUAL_PENGGUNA.md)

Step-by-step guide for installing the package, running experiments, and exporting a model for the device. The full reference is in the other pages of this folder (see section 9).

## 1. Install

Requires Python 3.10 or later.

```bash
git clone https://github.com/meizano/semg-pp-ml.git
cd semg-pp-ml
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -e ".[dl,ui]"
```

Choose extras as needed: `dl` (PyTorch, needed for deep and tiny models), `ui` (Streamlit app), `api` (REST backend), `dev` (tests). For the TinyML export, also install `onnx2tf`, `onnx_graphsurgeon`, `onnxsim`, `tf-keras` and TensorFlow (these were installed for the project).

Check the installation:

```bash
semg info
```

## 2. Prepare the data

Two kinds of data are supported.

**NinaPro DB8.** Put the `.mat` files in two folders under one root:

```
<root>/train/       S1_E1_A1.mat, S1_E1_A2.mat, ...
<root>/evaluation/  S1_E1_A3.mat, ...
```

Check the folder before training:

```bash
semg check-data --data-dir <root>
```

**Acquisition recordings** from `semg-acquisition`: a folder of session CSV files. `check-data` only checks NinaPro folders; acquisition folders are checked when training starts, and the error message names any problem.

## 3. Train one model

NinaPro:

```bash
semg train --dataset ninapro --data-dir <root> --prep raw --model tiny_cnn --epochs 30
```

Acquisition recordings:

```bash
semg train --dataset acquisition --data-dir <csv folder> --prep deployable --model svm
```

Results go to `outputs/` (change with `--output`): a JSON file with accuracy, F1, precision, recall, latency and the configuration used.

Useful flags:

- `--prep`: `raw`, `deployable` or `deployable_kalman` for acquisition data; any filter in the list for NinaPro.
- `--model`: for example `svm`, `rf`, `cnn1d`, `tiny_feature_mlp`, `tiny_cnn`. The full list is in [Models](models.md).
- `--epochs`, `--batch-size`: deep models only.
- `--no-save`, `--no-viz`: skip saving the model or the plots.
- `--set key=value`: override any configuration value, for example `--set dataset.subjects=[1,2]`.

## 4. Run a grid search

```bash
semg grid --grid-config config/grid_search.yaml --preps raw deployable --models svm rf
```

Writes `grid_search_summary.csv` in the output folder.

## 5. Export a model for the device

The export trains a tiny model on acquisition recordings and writes the files the firmware uses.

```bash
semg export-tinyml --data-dir <csv folder> --model tiny_feature_mlp --prep deployable --output outputs
```

- `--model tiny_feature_mlp` (Model A, 30 features) or `tiny_cnn` (Model B, 200 x 6 window).
- `--prep deployable` (required for Model A) or `deployable_kalman` (adds the optional Kalman step; the firmware must then enable it).
- `--test-vectors N`: number of test windows written to `test_vectors.h`.

Output folder `outputs/export_<model>_<prep>/`:

| File | Use |
|---|---|
| `model_data.h` | Int8 model as a C array, for the firmware |
| `preproc_params.h` | Sample rate, window, filter coefficients, scaler, quantisation, class-to-key map |
| `test_vectors.h` | Inputs and expected outputs to check the chip against |
| `report.md`, `report.json` | Accuracy (float and int8), size, MACs |
| `*.tflite` | The model file |

The command prints `PASS` when the int8 accuracy is within 2 percentage points of the float accuracy, and exits with code 1 on `FAIL`. Use a report only after it passes on real recordings. A run on synthetic data shows the pipeline works, not the accuracy.

## 6. Web app

```bash
streamlit run app.py
```

Pages: dataset check, preprocessing lab, training, grid search, saved results, and TinyML export. The TinyML Export page takes a folder of acquisition CSV files and runs the same export as the command line.

## 7. Run the tests

```bash
pip install -e ".[dl,dev]"
pytest
```

Expected: all tests pass (the golden tests are skipped if g++ is not installed, and fail only if the C++ output differs from Python beyond 1e-4).

## 8. Troubleshooting

| Problem | What to do |
|---|---|
| `Dataset folder not found` | Check `--data-dir`. For NinaPro it must contain `train` and `evaluation` folders. |
| `repetition ... cannot be held out` | Acquisition data has only one repetition. Record at least two. |
| `Unknown key` error | A configuration key is misspelled. The error names the key. |
| Deployable filter error about sample rate | Acquisition data must be sampled above 300 Hz (1000 Hz for the device). |
| `tiny_feature_mlp` error about input shape | Use `semg export-tinyml` or `--dataset acquisition --prep deployable`; the model takes feature vectors, not windows. |
| Export fails at the ONNX or TFLite step | Check that `onnx2tf`, `tf-keras` and TensorFlow are installed in the same Python environment. |
| NinaPro files are skipped | Files in MATLAB 7.3 (HDF5) format are not read. The log prints `[SKIP]`. |

## 9. More documentation

- [Getting started](getting-started.md), [How it works](how-it-works.md), [CLI reference](cli.md), [Configuration](configuration.md)
- [Data](data.md), [Models](models.md), [Grid search](grid-search.md), [Results](outputs.md)
- [Deployable preprocessing](deployable.md), [TinyML export](tinyml_export.md), [NinaPro benchmark](ninapro_benchmark.md)
- [Troubleshooting](troubleshooting.md), [Windows guide](windows_guide.md)
