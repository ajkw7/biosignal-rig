# Validation report

Synthetic sections check the pipeline against known ground truth; they are a regression test, not clinical validation.

## Filters vs independent scipy implementation

max |error| 3.21e-05, relative RMS error 1.13e-04 (float32 Rust vs float64 scipy).

## ECG beat detection, clean synthetic (150 ms tolerance, first 3 s excluded)

| fs | HR | beats | Se | PPV | timing bias ms | timing sd ms | p95 abs ms |
|---|---|---|---|---|---|---|---|
| 250 | 50 | 362 | 1.0000 | 1.0000 | +1.2 | 1.8 | 4.0 |
| 250 | 70 | 506 | 1.0000 | 1.0000 | +1.0 | 1.7 | 4.0 |
| 250 | 100 | 723 | 1.0000 | 1.0000 | +1.1 | 1.8 | 4.0 |
| 250 | 140 | 1009 | 1.0000 | 1.0000 | +1.2 | 1.8 | 4.0 |
| 360 | 50 | 362 | 1.0000 | 1.0000 | -0.2 | 0.7 | 2.8 |
| 360 | 70 | 506 | 1.0000 | 1.0000 | -0.2 | 0.7 | 2.8 |
| 360 | 100 | 723 | 1.0000 | 1.0000 | -0.2 | 0.8 | 2.8 |
| 360 | 140 | 1009 | 1.0000 | 1.0000 | -0.1 | 0.7 | 2.8 |

## ECG artefact rejection (synthetic, injected artefacts)

Fraction of fully-contaminated 1 s windows flagged:

- emg: 1.00  (flags raised: {'NOISY': 30})
- motion: 0.60  (flags raised: {'SATURATED': 15, 'EXCURSION': 15})
- flat: 1.00  (flags raised: {'FLAT': 30})
- mains: 1.00  (flags raised: {'NOISY': 25, 'MAINS': 25, 'EXCURSION': 1})
- dropout: 1.00  (flags raised: {'FLAT': 20})

False-flag rate on clean windows: 0.006 over 355 windows.

| beats scored | Se within scored beats | PPV | share of all true beats scored | TP | FP |
|---|---|---|---|---|---|
| ungated | 0.900 | 0.888 | 1.00 | 577 | 73 |
| gated | 1.000 | 1.000 | 0.68 | 435 | 0 |
| clean_only | 1.000 | 1.000 | 0.66 | 426 | 0 |

Gating removed 73 of 73 false-positive beats.


### Artefact amplitude sweep (48 s of continuous artefact over a 72 bpm ECG; R wave = 1 mV)

| artefact | amp mV | windows flagged | beat Se (no gating) | beat PPV (no gating) |
|---|---|---|---|---|
| emg | 0.03 | 0.00 | 1.000 | 1.000 |
| emg | 0.06 | 0.31 | 1.000 | 1.000 |
| emg | 0.1 | 0.99 | 1.000 | 1.000 |
| emg | 0.2 | 1.00 | 1.000 | 0.994 |
| emg | 0.45 | 1.00 | 1.000 | 0.350 |
| mains | 0.1 | 0.97 | 1.000 | 1.000 |
| mains | 0.2 | 1.00 | 1.000 | 1.000 |
| mains | 0.4 | 1.00 | 1.000 | 1.000 |
| mains | 0.9 | 1.00 | 1.000 | 1.000 |

## Per-beat gating (held-out synthetic records with random artefact mixes)

Objective J = (kept TP - 5 x kept FP) / true beats. Thresholds tuned on seeds 100-109, scored on seeds 0-9.

| policy | true beats kept | PPV | J |
|---|---|---|---|
| none | 0.909 | 0.9569 | 0.704 |
| window +-1 (v1 rule) | 0.687 | 0.9989 | 0.683 |
| hybrid, default thresholds (c=0.8/0.9) | 0.809 | 1.0000 | 0.809 |
| hybrid, tuned | 0.849 | 0.9983 | 0.841 |

Tuned choice: hf_max 0.35, mains_max 0.1, c 0.2, c_strict 0.8. Gain over default thresholds on the held-out set: +0.032 J. Parameters on the boundary of the search grid: c, so the objective is nearly flat there and the tuned values are not adopted. Tuned on synthetic data only.

Ectopic beats (10 % PVC-like, 56 beats): detection Se 1.000, PPV 1.000; 100% of ectopic beats have corr < 0.8 vs 0.0% of normal beats (median ectopic corr 0.68).

Sub-rail 1.2 mV / 1 Hz baseline wander (18 s x 5 records): window flags raised in 1% of windows; 79% of beats have corr < 0.8; beat timing stays correct (TP 107, FP 0).

## PPG round trip (synthetic red/IR, R = (110 - SpO2)/25)

| true HR | true SpO2 | HR est | SpO2 est |
|---|---|---|---|
| 55 | 88 | 55.0 | 88.1 |
| 55 | 94 | 55.0 | 94.0 |
| 55 | 99 | 55.0 | 99.0 |
| 75 | 88 | 75.0 | 88.1 |
| 75 | 94 | 75.0 | 94.0 |
| 75 | 99 | 75.0 | 99.0 |
| 110 | 88 | 109.1 | 88.1 |
| 110 | 94 | 109.1 | 94.0 |
| 110 | 99 | 109.1 | 99.0 |
| 150 | 88 | 150.0 | 88.0 |
| 150 | 94 | 150.0 | 94.0 |
| 150 | 99 | 150.0 | 99.1 |

Finger-off flags seen: [1] (1 = FINGER_OFF).

## EMG bursts (synthetic)

Onset error: median 29 ms, max 31 ms over 15/15 bursts detected. Offset error: median 290 ms, max 332 ms. Spurious onsets: 0.

## MIT-BIH (real data)

Not run: no local WFDB records supplied (`--mitdb-dir`).
