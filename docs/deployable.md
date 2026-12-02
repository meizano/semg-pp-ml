# Deployable preprocessing (Phase 2)

The device filters the signal causally, one sample at a time. The `deployable` method in
this repository is the same chain, so the model sees on the PC what the firmware produces.

## Filter chain

Per channel, all second-order RBJ biquads (transposed direct form II), run in this order:

| Stage | Type | Parameters |
|---|---|---|
| 1 | High-pass | 20 Hz, Q 0.707 |
| 2 | Notch (mains) | 50 Hz, Q 5 |
| 3 | Low-pass | 150 Hz, Q 0.707 |

The first sample of each channel sets the high-pass to its steady state, so the sensor's
DC offset (about 1.65 V) gives no start-up transient. Output is in normalised units:
ADC counts minus 2048, divided by 2048.

The coefficients are computed in `src/semg_pp_ml/preprocessing/deployable.py` and
are the same formulas as `semg-device/lib/emg_dsp/src/emg_dsp.h`.

## Optional Kalman step

After the band-pass chain, each channel can run a scalar Kalman step (random-walk model)
on the normalised signal. It is off by default.

- Python: `DeployableFilter(fs, kalman=KalmanParams(q, r))`, or method `deployable_kalman`.
- Firmware: `ChannelFilter::setKalman(q, r)` in `emg_dsp.h`. The sketch does not call it.

Per sample: `p += q`, `k = p / (p + r)`, `x += k (z - x)`, `p *= (1 - k)`. The first sample
sets `x = z` and `p = r`. Defaults `q = 1e-4`, `r = 1e-3` (steady gain about 0.27) are a
starting point to tune on acquisition data. They are not the NinaPro `KalmanConfig` values,
which are in other units.

## Features

`FeatureStream` (and `window_features`) compute the streaming features of
`semg-device/lib/emg_dsp/src/emg_features.h`:

- MAV, RMS, WL (waveform length)
- ZC: zero crossings with a dead zone
- SSC: slope sign changes with a dead zone

## Golden test

`tests/test_deployable.py` compiles the C++ harness from `semg-device/tests/golden`, runs
the same recording through it, with the Kalman step off and on, and requires:

- filtered signal: max error below 1e-4 (normalised units);
- window features: max error below 1e-4.

Last measured errors on the test recording: without Kalman, filtered signal 4.1e-6 and
features 2.6e-5; with Kalman, 3.9e-6 and 1.5e-5. The test is skipped if g++ or
`semg-device` is missing.

## Use

```bash
semg train --dataset acquisition --data-dir <csv folder> --prep deployable --model svm
```

`deployable` applies to acquisition data only. On NinaPro data it is rejected.

## Not yet

- Tuning `q` and `r` on real acquisition recordings (the defaults are untuned).
- Offline-only methods (`butterworth`, `butterworth_kalman`, `notch` use `filtfilt`;
  `vmd` and `wavelet`) cannot run on the device. They are listed in
  `OFFLINE_ONLY_METHODS` in `config/models.py`.
