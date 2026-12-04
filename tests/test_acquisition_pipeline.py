"""Phase 1: training from a semg-acquisition CSV folder (dataset.source = acquisition)."""
import numpy as np
import pytest

from semg_pp_ml.cli import main
from semg_pp_ml.config.models import AcquisitionSettings, ExperimentConfig
from semg_pp_ml.data.acquisition_dataset import prepare_acquisition_dataset
from semg_pp_ml.data.synthetic_acquisition import write_synthetic_dataset
from semg_pp_ml.experiments.runner import prepare_dataset_for_prep

FS = 1000  # the device rate; the deployable filter cannot run below about 300 Hz
SETTINGS = AcquisitionSettings(fs=FS, window_samples=40, step_samples=20, trim_ms=20,
                               purity_threshold=0.9)
SMALL = ["--set", f"dataset.acquisition.fs={FS}", "--set", "dataset.acquisition.window_samples=40",
         "--set", "dataset.acquisition.step_samples=20", "--set", "dataset.acquisition.trim_ms=20"]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("acq_pipeline")
    write_synthetic_dataset(d, participants=2, sessions=2, blocks=2, fs=FS,
                            prep_ms=200, action_ms=400, rest_ms=300, transition_ms=0, seed=3)
    return d


def test_prepared_data_has_trainer_keys_and_13_classes(folder):
    data = prepare_acquisition_dataset(folder, SETTINGS)
    assert data["n_classes"] == 13
    assert data["X_tr"].shape[1:] == (40, 6) and data["X_te"].shape[1:] == (40, 6)
    assert data["y_tr"].shape[1] == data["y_te"].shape[1] == 13
    assert data["le"].classes_[0] == "rest" and data["le"].classes_[1] == "P1"
    assert data["test_repetition"] == 2  # highest repetition is held out by default


def test_test_set_is_exactly_the_held_out_repetition(folder):
    from semg_pp_ml.data.acquisition_loader import load_windows
    from semg_pp_ml.data.acquisition_dataset import to_acquisition_config
    data = prepare_acquisition_dataset(folder, SETTINGS)
    ws, _ = load_windows(folder, to_acquisition_config(SETTINGS))
    reps = ws.meta["repetition"].to_numpy()
    rep = data["test_repetition"]
    assert data["preprocessing_result"].metrics["n_test_windows"] == int((reps == rep).sum())
    assert data["preprocessing_result"].metrics["n_train_windows"] == int(((reps >= 0) & (reps != rep)).sum())


def test_scaler_fit_on_training_windows_only(folder):
    data = prepare_acquisition_dataset(folder, SETTINGS)
    assert np.allclose(data["X_tr"].reshape(-1, 6).mean(axis=0), 0, atol=1e-5)


def test_single_repetition_cannot_be_held_out(tmp_path):
    write_synthetic_dataset(tmp_path, participants=1, sessions=1, blocks=1, fs=FS,
                            prep_ms=200, action_ms=400, rest_ms=300, transition_ms=0, seed=4)
    with pytest.raises(ValueError, match="cannot be held out"):
        prepare_acquisition_dataset(tmp_path, SETTINGS)


def test_runner_routes_acquisition_source(folder):
    cfg = ExperimentConfig()
    cfg.dataset.source = "acquisition"
    cfg.dataset.root = folder
    cfg.dataset.acquisition = SETTINGS
    data = prepare_dataset_for_prep(cfg, "vmd")
    assert data["method"] == "raw"  # filters are not applied on acquisition data yet


def test_cli_train_on_acquisition_csv(folder, tmp_path, capsys):
    code = main(["train", "--dataset", "acquisition", "--data-dir", str(folder),
                 "--model", "svm", "--output", str(tmp_path / "out"),
                 "--no-viz", "--no-save", *SMALL])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Accuracy" in out
    assert (tmp_path / "out" / "result_svm_raw.json").exists()


def test_deployable_route_filters_and_labels_method(folder):
    cfg = ExperimentConfig()
    cfg.dataset.source = "acquisition"
    cfg.dataset.root = folder
    cfg.dataset.acquisition = SETTINGS
    raw = prepare_dataset_for_prep(cfg, "raw")
    dep = prepare_dataset_for_prep(cfg, "deployable")
    assert dep["method"] == "deployable"
    assert dep["X_tr"].shape == raw["X_tr"].shape
    assert np.isfinite(dep["X_tr"]).all()
    assert not np.allclose(dep["X_tr"], raw["X_tr"])  # the filter changed the signal


def test_deployable_kalman_route_adds_kalman_step(folder):
    cfg = ExperimentConfig()
    cfg.dataset.source = "acquisition"
    cfg.dataset.root = folder
    cfg.dataset.acquisition = SETTINGS
    dep = prepare_dataset_for_prep(cfg, "deployable")
    kal = prepare_dataset_for_prep(cfg, "deployable_kalman")
    assert kal["method"] == "deployable_kalman"
    assert kal["X_tr"].shape == dep["X_tr"].shape
    assert not np.allclose(kal["X_tr"], dep["X_tr"])


def test_deployable_is_rejected_for_ninapro_data():
    from semg_pp_ml.preprocessing.filters import apply_preprocessing
    from semg_pp_ml.config.models import PreprocessingConfig
    with pytest.raises(ValueError, match="acquisition"):
        apply_preprocessing(np.zeros((10, 6)), 2000, "deployable", PreprocessingConfig())


def test_offline_only_methods_are_tagged():
    from semg_pp_ml.config.models import OFFLINE_ONLY_METHODS
    assert {"butterworth", "butterworth_kalman", "notch", "vmd", "wavelet"} == set(OFFLINE_ONLY_METHODS)


def test_feature_representation_gives_30_scaled_features(folder):
    from semg_pp_ml.data.acquisition_dataset import prepare_acquisition_dataset
    data = prepare_acquisition_dataset(folder, SETTINGS, method="deployable", deployable=True,
                                       representation="features")
    assert data["X_tr"].shape[1:] == (30,) and data["X_te"].shape[1:] == (30,)
    assert np.allclose(data["X_tr"].mean(axis=0), 0, atol=1e-4)


def test_gesture_names_map_to_p_codes():
    from semg_pp_ml.data.gesture_codes import GESTURE_CODES, to_gesture_code
    assert len(GESTURE_CODES) == 12
    assert sorted(set(GESTURE_CODES.values()), key=lambda c: int(c[1:])) == [f"P{i}" for i in range(1, 13)]
    assert to_gesture_code("Telunjuk Atas") == "P1"
    assert to_gesture_code("  Kelingking Bawah ") == "P12"
    assert to_gesture_code("P5") == "P5"  # already a code: unchanged
    assert to_gesture_code("rest") == "rest"
