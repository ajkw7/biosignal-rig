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
| ungated | 0.900 | 0.914 | 1.00 | 577 | 54 |
| gated | 1.000 | 1.000 | 0.68 | 435 | 0 |
| clean_only | 1.000 | 1.000 | 0.66 | 426 | 0 |

Gating removed 54 of 54 false-positive beats.


### Artefact amplitude sweep (48 s of continuous artefact over a 72 bpm ECG; R wave = 1 mV)

| artefact | amp mV | windows flagged | beat Se (no gating) | beat PPV (no gating) |
|---|---|---|---|---|
| emg | 0.03 | 0.00 | 1.000 | 1.000 |
| emg | 0.06 | 0.31 | 1.000 | 1.000 |
| emg | 0.1 | 0.99 | 1.000 | 1.000 |
| emg | 0.2 | 1.00 | 1.000 | 1.000 |
| emg | 0.45 | 1.00 | 1.000 | 0.399 |
| mains | 0.1 | 0.97 | 1.000 | 1.000 |
| mains | 0.2 | 1.00 | 1.000 | 1.000 |
| mains | 0.4 | 1.00 | 1.000 | 1.000 |
| mains | 0.9 | 1.00 | 1.000 | 1.000 |

## Per-beat gating (held-out synthetic records with random artefact mixes)

Objective J = (kept TP - 5 x kept FP) / true beats. Thresholds tuned on seeds 100-109, scored on seeds 0-9.

| policy | true beats kept | PPV | J |
|---|---|---|---|
| none | 0.908 | 0.9703 | 0.769 |
| window +-1 (v1 rule) | 0.687 | 1.0000 | 0.687 |
| hybrid, default thresholds (c=0.8/0.9) | 0.810 | 1.0000 | 0.810 |
| hybrid, tuned | 0.856 | 0.9966 | 0.841 |

Tuned choice: hf_max 0.35, mains_max 0.1, c 0.2, c_strict 0.6. Gain over default thresholds on the held-out set: +0.031 J. Parameters on the boundary of the search grid: c, c_strict, so the objective is nearly flat there and the tuned values are not adopted. Tuned on synthetic data only.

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

### Onset check (one event per recording, after a good quality window)

`unchecked` counts threshold crossings. The rest is what the firmware sends: onsets at once, then a verdict 0.36 s after each.

| event | recordings | unchecked | at once | retracted | standing | report after start, median / max ms |
|---|---|---|---|---|---|---|
| burst | 60 | 60 | 60 | 0 | 60 | 29 / 32 |
| mains | 60 | 100 | 0 | 0 | 0 | - |
| rail | 60 | 100 | 0 | 0 | 0 | - |
| flat | 60 | 120 | 60 | 60 | 0 | - |

## MIT-BIH (real data)

Kept from an earlier run, not repeated with this one: 100, 101, 103, 105, 106, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, 234.

Ventricular flutter, excluded from scoring as in AAMI EC57: record 207, 143 s.

| record | beats | Se | PPV | FP | FN | windows flagged |
|---|---|---|---|---|---|---|
| 100 | 2269 | 0.9996 | 1.0000 | 0 | 1 | 0/1805 |
| 101 | 1861 | 0.9995 | 0.9979 | 4 | 1 | 6/1805 |
| 103 | 2081 | 0.9995 | 1.0000 | 0 | 1 | 3/1805 |
| 105 | 2568 | 0.9981 | 0.9719 | 74 | 5 | 16/1805 |
| 106 | 2025 | 0.9990 | 1.0000 | 0 | 2 | 19/1805 |
| 108 | 1760 | 0.9938 | 0.8978 | 199 | 11 | 67/1805 |
| 109 | 2527 | 0.9980 | 1.0000 | 0 | 5 | 0/1805 |
| 111 | 2121 | 0.9995 | 0.9995 | 1 | 1 | 13/1805 |
| 112 | 2535 | 1.0000 | 1.0000 | 0 | 0 | 2/1805 |
| 113 | 1792 | 0.9994 | 1.0000 | 0 | 1 | 2/1805 |
| 114 | 1877 | 0.9989 | 0.9989 | 2 | 2 | 74/1805 |
| 115 | 1950 | 0.9995 | 1.0000 | 0 | 1 | 10/1805 |
| 116 | 2409 | 0.9917 | 0.9992 | 2 | 20 | 16/1805 |
| 117 | 1532 | 1.0000 | 1.0000 | 0 | 0 | 1/1805 |
| 118 | 2274 | 1.0000 | 1.0000 | 0 | 0 | 2/1805 |
| 119 | 1984 | 1.0000 | 1.0000 | 0 | 0 | 20/1805 |
| 121 | 1860 | 0.9995 | 1.0000 | 0 | 1 | 40/1805 |
| 122 | 2471 | 1.0000 | 1.0000 | 0 | 0 | 0/1805 |
| 123 | 1515 | 0.9980 | 1.0000 | 0 | 3 | 3/1805 |
| 124 | 1617 | 0.9975 | 1.0000 | 0 | 4 | 71/1805 |
| 200 | 2597 | 0.9992 | 0.9985 | 4 | 2 | 9/1805 |
| 201 | 1959 | 0.9781 | 1.0000 | 0 | 43 | 56/1805 |
| 202 | 2134 | 0.9977 | 1.0000 | 0 | 5 | 12/1805 |
| 203 | 2975 | 0.9872 | 0.9846 | 46 | 38 | 40/1805 |
| 205 | 2652 | 0.9989 | 1.0000 | 0 | 3 | 0/1805 |
| 207 | 1856 | 0.9989 | 0.9973 | 5 | 2 | 17/1805 |
| 208 | 2950 | 0.9946 | 0.9976 | 7 | 16 | 12/1805 |
| 209 | 3001 | 1.0000 | 0.9997 | 1 | 0 | 4/1805 |
| 210 | 2645 | 0.9856 | 0.9985 | 4 | 38 | 2/1805 |
| 212 | 2744 | 1.0000 | 1.0000 | 0 | 0 | 7/1805 |
| 213 | 3245 | 0.9982 | 0.9988 | 4 | 6 | 0/1805 |
| 214 | 2258 | 0.9987 | 1.0000 | 0 | 3 | 4/1805 |
| 215 | 3358 | 1.0000 | 1.0000 | 0 | 0 | 3/1805 |
| 219 | 2151 | 1.0000 | 1.0000 | 0 | 0 | 39/1805 |
| 220 | 2044 | 1.0000 | 1.0000 | 0 | 0 | 0/1805 |
| 221 | 2423 | 0.9975 | 1.0000 | 0 | 6 | 8/1805 |
| 222 | 2479 | 0.9996 | 0.9984 | 4 | 1 | 148/1805 |
| 223 | 2601 | 0.9996 | 1.0000 | 0 | 1 | 4/1805 |
| 228 | 2049 | 0.9976 | 0.9903 | 20 | 5 | 175/1805 |
| 230 | 2252 | 1.0000 | 1.0000 | 0 | 0 | 1/1805 |
| 231 | 1568 | 1.0000 | 1.0000 | 0 | 0 | 73/1805 |
| 232 | 1777 | 1.0000 | 0.9978 | 4 | 0 | 196/1805 |
| 233 | 3074 | 0.9997 | 1.0000 | 0 | 1 | 0/1805 |
| 234 | 2749 | 0.9996 | 1.0000 | 0 | 1 | 9/1805 |
