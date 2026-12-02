"""Phase 1 data layer: semg-acquisition CSV loader, labelling, windows, splits, leakage."""
import numpy as np
import pandas as pd
import pytest

from semg_pp_ml.data.acquisition_loader import (
    IGNORE,
    RAW_COLS,
    REST_LABEL,
    AcquisitionConfig,
    fit_scaler,
    label_samples,
    load_windows,
    make_splits,
    make_windows,
    read_dataset,
    read_session_csv,
    to_int_labels,
)
from semg_pp_ml.data.synthetic_acquisition import write_synthetic_dataset

FS = 200  # small rate keeps the tests fast; the loader takes fs from the config
CFG = AcquisitionConfig(fs=FS, window_samples=40, step_samples=20, trim_ms=20,
                        drop_transitions=True, purity_threshold=0.9)


@pytest.fixture(scope="module")
def synthetic_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("acq")
    write_synthetic_dataset(folder, participants=2, sessions=2, blocks=2, fs=FS,
                            prep_ms=200, action_ms=400, rest_ms=300, transition_ms=0, seed=1)
    return folder


def test_read_session_csv_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"sample_index": [0], "phase": ["REST"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        read_session_csv(bad)


def test_read_session_csv_uses_file_stem_when_ids_empty(tmp_path):
    f = tmp_path / "P09_S3.csv"
    cols = {"sample_index": [0, 1], "phase": ["REST", "REST"], "is_transition": [0, 0],
            "gesture": ["", ""], "participant_id": ["", ""], "session_id": ["", ""]}
    for c in RAW_COLS:
        cols[c] = [2048, 2049]
    pd.DataFrame(cols).to_csv(f, index=False)
    df = read_session_csv(f)
    assert set(df["participant_id"]) == {"P09_S3"} and set(df["session_id"]) == {"P09_S3"}


def test_labels_cover_all_gestures_and_rest(synthetic_folder):
    labelled = label_samples(read_dataset(synthetic_folder), CFG)
    labelled, mapping = to_int_labels(labelled)
    assert mapping["rest"] == REST_LABEL
    assert [mapping[f"P{i}"] for i in range(1, 13)] == list(range(1, 13))  # natural order
    kept = labelled[labelled["keep"]]
    assert set(kept["y"].unique()) == set(range(0, 13))


def test_trim_removes_samples_at_both_ends_of_action(synthetic_folder):
    labelled = label_samples(read_dataset(synthetic_folder), CFG)
    first = labelled[(labelled["participant_id"] == "P01") & (labelled["session_id"] == "S1")]
    trial0 = first[first["trial"] == 0]
    action = trial0[trial0["phase"] == "ACTION"]
    kept_action = action[action["keep"]]
    assert len(action) == 400 * FS // 1000
    assert len(kept_action) == len(action) - 2 * CFG.trim_samples


def test_transitions_are_dropped(synthetic_folder):
    cfg = AcquisitionConfig(**{**CFG.__dict__, "drop_transitions": True})
    df = read_dataset(synthetic_folder)
    df.loc[df.index[:5], "is_transition"] = 1
    labelled = label_samples(df, cfg)
    assert not labelled.loc[labelled["keep"], "is_transition"].any()


def test_windows_have_expected_shape_and_pure_labels(synthetic_folder):
    ws, mapping = load_windows(synthetic_folder, CFG)
    assert ws.X.shape[1:] == (CFG.window_samples, 6)
    assert len(ws.y) == len(ws.X) == len(ws.meta) > 0
    assert set(np.unique(ws.y)) <= set(range(0, 13))
    assert (ws.y != IGNORE).all()


def test_windows_never_cross_trial_boundaries(synthetic_folder):
    labelled, _ = to_int_labels(label_samples(read_dataset(synthetic_folder), CFG))
    ws = make_windows(labelled, CFG)
    key = ws.meta[["participant_id", "session_id", "trial"]].astype(str).agg("|".join, axis=1)
    # each window stays within one trial: its start sample belongs to that trial
    for (pid, sid, tid), start in zip(ws.meta[["participant_id", "session_id", "trial"]].to_numpy(),
                                      ws.meta["start_sample"].to_numpy()):
        rows = labelled[(labelled["participant_id"] == pid) & (labelled["session_id"] == sid)]
        seg = rows[(rows["sample_index"] >= start) & (rows["sample_index"] < start + CFG.window_samples)]
        assert (seg["trial"] == tid).all()
    assert key.nunique() > 0


@pytest.mark.parametrize("scheme", ["repetition", "cross_subject", "cross_session"])
def test_splits_are_disjoint_and_cover_test_windows(synthetic_folder, scheme):
    ws, _ = load_windows(synthetic_folder, CFG)
    folds = make_splits(ws.meta, scheme)
    assert folds
    for name, train, test in folds:
        assert len(np.intersect1d(train, test)) == 0, name
        assert len(test) > 0 and len(train) > 0, name


def test_no_trial_leaks_between_train_and_test(synthetic_folder):
    ws, _ = load_windows(synthetic_folder, CFG)
    meta = ws.meta
    for scheme in ["repetition", "cross_subject", "cross_session"]:
        for name, train, test in make_splits(meta, scheme):
            tr = set(map(tuple, meta.iloc[train][["participant_id", "session_id", "trial"]].to_numpy()))
            te = set(map(tuple, meta.iloc[test][["participant_id", "session_id", "trial"]].to_numpy()))
            assert not (tr & te), f"{scheme}/{name} shares trials"


def test_cross_subject_and_session_semantics(synthetic_folder):
    ws, _ = load_windows(synthetic_folder, CFG)
    meta = ws.meta
    for _, train, test in make_splits(meta, "cross_subject"):
        assert not set(meta.iloc[train]["participant_id"]) & set(meta.iloc[test]["participant_id"])
    for _, train, test in make_splits(meta, "cross_session"):
        assert set(meta.iloc[train]["session_id"]) != set(meta.iloc[test]["session_id"])


def test_scaler_is_fit_on_training_windows_only(synthetic_folder):
    ws, _ = load_windows(synthetic_folder, CFG)
    _, train, test = make_splits(ws.meta, "cross_subject")[0]
    sc = fit_scaler(ws.X[train])
    manual = ws.X[train].reshape(-1, 6).mean(axis=0)
    assert np.allclose(sc.mean, manual)
    assert not np.allclose(sc.mean, ws.X.reshape(-1, 6).mean(axis=0))  # test data not used
    z = sc.apply(ws.X[train]).reshape(-1, 6)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-6)


def test_synthetic_writer_produces_one_file_per_session(tmp_path):
    files = write_synthetic_dataset(tmp_path, participants=2, sessions=2, blocks=1, fs=FS,
                                    prep_ms=100, action_ms=200, rest_ms=100, seed=2)
    assert sorted(f.name for f in files) == ["P01_S1.csv", "P01_S2.csv", "P02_S1.csv", "P02_S2.csv"]
    df = read_session_csv(files[0])
    assert set(df["phase"]) == {"PREPARATION", "ACTION", "REST"}
    assert df["sample_index"].is_monotonic_increasing
