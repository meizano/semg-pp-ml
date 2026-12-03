# NinaPro DB8 benchmark: setup and status

Offline benchmark that runs alongside the acquisition data (plan Phase 5).

## Data

Location (WSL filesystem, read from Windows):

| Purpose | Windows path | WSL path |
|---|---|---|
| Train | `//wsl.localhost/Ubuntu/home/toor/db8_local/train` | `/home/toor/db8_local/train` |
| Evaluation | `//wsl.localhost/Ubuntu/home/toor/db8_local/evaluation` | `/home/toor/db8_local/evaluation` |

- Use forward slashes. Python cannot open the backslash form of the UNC path.
- `train`: A1 and A2 for subjects 1-12 (24 files, about 1 GB each).
- `evaluation`: A3 for subjects 1-12 (12 files, about 230 MB each). A3 is the held-out test set.
- Files are MATLAB 5.0 (`.mat`, readable by scipy). Keys: `emg` (16 channels, 2 kHz), `stimulus`, `restimulus`, `glove`, `repetition`.

Note: the description in an earlier message said subjects 1-10. The folders hold 12 subjects. The config default lists 1-10, so a run uses 1-10 unless `dataset.subjects` is changed. Record which set a result used.

## Command

```bash
semg train --dataset ninapro --data-dir //wsl.localhost/Ubuntu/home/toor/db8_local \
  --prep raw --model tiny_cnn --epochs 5 --no-viz --no-save \
  --set dataset.subjects=[1,2]
```

The loader uses `train_dir=train` and `eval_dir=evaluation` under `--data-dir`. The evaluation folder is used as the test set when it contains `.mat` files.

Settings used by NinaPro: 6 channels `[3, 4, 5, 11, 12, 13]`, 6 classes `[0..5]`, fs 2000, window 400, overlap 100 (step 300). These are in `signal.*` and `dataset.*` in the config.

## Results so far

| Run | Subjects | Model | Prep | Epochs | Held-out accuracy (A3) |
|---|---|---|---|---|---|
| Smoke test | 1-2 | tiny_cnn | raw | 5 | 65.85% |
| Full run | 1-10 (train A1/A2, test A3) | tiny_cnn | raw | 30 max (stopped at 19, patience 15) | 66.10% (F1 0.575) |

The smoke test is only a check that the pipeline runs. The full run is the first NinaPro result for this pipeline: 45.7 M training samples, 5.3 M evaluation samples, 1134 parameters, 201 s of training. No files were skipped. F1 is the value the metrics module reports (0.575); precision 0.583, recall 0.661.

Loaded for that run: 9.2 M training samples (4 files), 1.06 M evaluation samples (2 files).

## Memory and time estimate for subjects 1-10

- Samples scale with subjects: about 4.6 M per subject for A1 and A2 together, so about 46 M for 10 subjects.
- Kept channels: 6 of 16, float32. About 1.1 GB for the training samples.
- Windows: step 300, so about 150 k training windows of 400 x 6 float32, about 1.4 GB.
- Peak memory is set by `scipy.io.loadmat`, which reads all variables of one file (about 1 GB each). Expect a few GB at the peak.

An earlier estimate of 18 GB was too high. It counted 16 channels and a smaller step. The whole run should fit in the 30 GB of this machine, with the WSL job already running, but do not run it while another heavy job is active.

## Plan

1. Wait until the WSL job (`db8_loso_100ep_logged.py`) finishes.
2. Run the 10-subject command above, one model at a time, with a fixed seed.
3. Report the subject set, split, epochs, accuracy and time in the results table.
4. Compare with the acquisition results only on the same metric, not as the same test.

## Known issues

- The loader prints `[SKIP]` and continues for files it cannot read (for example MATLAB v7.3 HDF5 files). Check the log for skipped files before trusting a run.
- `load_mat_files_from_folder` loads all variables of each file, including `acc`, `gyro`, `mag`. This is slow over the WSL share and could be restricted to the keys used.
