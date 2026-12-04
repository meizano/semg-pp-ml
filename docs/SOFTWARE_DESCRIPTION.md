# Software description: semg-pp-ml

## 1. Identification

| Item | Value |
|---|---|
| Name | semg-pp-ml (sEMG preprocessing and machine learning platform) |
| Version | 0.2.0 (from `pyproject.toml`); use the commit hash of the registered release |
| Type | Python package with a command-line tool (`semg`), a Streamlit web app and an optional REST API |
| Purpose | Preprocess surface EMG, build windows, train and evaluate gesture classifiers, and export tiny models for a microcontroller |
| Part of | Thesis "Machine Learning-Based sEMG Finger-Palm Gesture Classification for One-Handed Mixed Reality Text Input" (Universiti Teknikal Malaysia Melaka) |
| Language | Python 3.10 or later |
| Repository | https://github.com/meizano/semg-pp-ml |
| Copyright holder | [Name of copyright holder, to be filled in] |
| License | [To be decided. The README mentions MIT, but no LICENSE file is in the repository.] |

## 2. Functions

1. **Data loading.** Reads two kinds of recording:
   - NinaPro DB8 `.mat` files (MATLAB 5 format), with EMG, stimulus and glove channels.
   - Session CSV folders exported by `semg-acquisition`, with labelling by protocol phase, trimming of phase edges, and removal of transition samples.
2. **Preprocessing.** Butterworth, Kalman, combined Butterworth-Kalman, VMD, wavelet and notch filters (offline), and a causal "deployable" filter chain (high-pass 20 Hz, notch 50 Hz, low-pass 150 Hz) that matches the firmware in `semg-device`. Signal metrics (SNR, PSD, RMSE) and an on-disk cache.
3. **Windowing and splitting.** Sliding windows (NinaPro: 400 samples, overlap 100; acquisition: 200 samples, step 100). Splits by repetition, so overlapping windows of one recording never cross the train/test boundary. Scaler fitted on training data only.
4. **Models.** Classical (SVM, random forest, k-NN, LDA, naive Bayes), deep learning (CNN, LSTM, GRU, transformer, TCN), graph models, and tiny models for the device:
   - Model A, `tiny_feature_mlp`: 30 features per window (MAV, RMS, WL, ZC, SSC for six channels) into a 32-16 network.
   - Model B, `tiny_cnn`: a small one-dimensional convolutional network on the 200 x 6 window.
5. **Experiments.** Single runs (`semg train`) and grid searches over preprocessing and model (`semg grid`), with JSON results, models, plots and a summary CSV.
6. **Export for the device.** `semg export-tinyml` trains a tiny model and writes a TensorFlow Lite int8 model and C headers (`model_data.h`, `preproc_params.h`, `test_vectors.h`), with an accuracy report. The report states whether the int8 model is within 2 percentage points of the float model.
7. **Augmentation.** Label-preserving augmentation of windows and a synthetic sEMG generator.
8. **Interfaces.** Command-line tool, Streamlit app (dataset check, preprocessing lab, training, grid search, TinyML export), and an optional FastAPI backend with JWT login.

## 3. Components

| Path | Content |
|---|---|
| `src/semg_pp_ml/cli.py` | `semg` command: train, grid, export-tinyml, check-data, info, init-config, augment |
| `src/semg_pp_ml/config/` | Configuration models (pydantic), YAML loading, `--set` overrides |
| `src/semg_pp_ml/data/` | `.mat` and CSV loading, labelling, windowing, splitting |
| `src/semg_pp_ml/preprocessing/` | Filters, deployable chain, Kalman, cache, metrics |
| `src/semg_pp_ml/models/` | Classical, deep, transformer, graph and tiny models; registry |
| `src/semg_pp_ml/experiments/` | Single run, grid search, result files |
| `src/semg_pp_ml/export/` | TinyML export (ONNX, TFLite int8, headers, report) |
| `src/semg_pp_ml/augmentation/` | Augmentation and synthetic data |
| `src/semg_pp_ml/api/` | Optional REST backend |
| `app.py`, `pages/` | Streamlit web app |
| `config/` | Default configuration and grid-search definition |
| `tests/` | pytest suite (103 tests at the last run) |
| `docs/` | User documentation |

## 4. Inputs and outputs

- **Inputs:** NinaPro DB8 folder (`S<subject>_*.mat` files, `train` and `evaluation` subfolders); or a folder of acquisition CSV files from `semg-acquisition`; YAML configuration.
- **Outputs:** `outputs/` folder (or `--output`): result JSON per run, model files (`.pkl` or `.pt`), plots, grid summary CSV. TinyML export folder with `.tflite`, three C headers, `report.md` and `report.json`.

## 5. Technology and dependencies

- Python 3.10+; numpy, scipy, pandas, scikit-learn, PyWavelets, vmdpy, pydantic (core).
- Optional extras: `dl` (PyTorch), `ui` (Streamlit, Plotly), `api` (FastAPI, SQLAlchemy), `dev` (pytest, ruff).
- TinyML export: ONNX, onnx2tf, TensorFlow (for the TFLite converter), tf-keras.

## 6. Status and verification

| Item | Status |
|---|---|
| Unit and integration tests | 103 passed (full suite, latest run) |
| Golden tests against the C++ filter in `semg-device` | Passed (filter and features, Kalman off and on) |
| NinaPro DB8, subjects 1-10, `tiny_cnn`, raw input | Held-out accuracy 66.10 % (baseline; not a final result) |
| TinyML export on synthetic data | Passed the 2-point int8 check (synthetic data only) |
| TinyML export on real recordings | **Not done.** No real acquisition recordings yet. |

## 7. Limitations

- The NinaPro result is a baseline with a single model and no grid search.
- The tiny-model accuracy check has not been run on real recordings.
- The NinaPro loader reads MATLAB 5 files; HDF5 (v7.3) files are skipped with a message.
- The deployable filter needs a sampling rate above 300 Hz.

## 8. Authorship and development

- Written by the project author and developed with AI assistance (Claude, by Anthropic). The author reviewed the code and the tests. The git history is the authoritative record.
- Copyright holder: [Name, to be filled in]. Date of first release: [to be filled in].

## 9. Related software

- `semg-device`: firmware and shared filter library; the golden tests compile its header.
- `semg-acquisition`: records the sessions this package trains on.
