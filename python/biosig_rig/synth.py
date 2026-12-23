"""Synthetic ECG / PPG / EMG with known ground truth.

Synthetic data can only show that the pipeline does what it claims on signals that look like
the model. It is a regression test and a stress rig, not a substitute for a real reference
dataset (see validate.py --mitdb-dir for that).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# (offset s, amplitude mV, width s) for P, Q, R, S, T
_WAVES = [(-0.20, 0.12, 0.025), (-0.035, -0.12, 0.010), (0.0, 1.0, 0.011), (0.035, -0.25, 0.011), (0.26, 0.30, 0.050)]


_PVC = [(0.0, 1.3, 0.030), (0.03, -0.4, 0.030), (0.22, -0.55, 0.070)]


@dataclass
class Artefact:
    kind: str  # "emg" | "motion" | "flat" | "mains" | "dropout"
    start_s: float
    dur_s: float
    amp: float | None = None  # mV; None -> default for the kind


@dataclass
class EcgRecord:
    fs: float
    x: np.ndarray
    r_idx: np.ndarray
    artefacts: list = field(default_factory=list)
    rail: float = 2.5
    ectopic_idx: np.ndarray = field(default_factory=lambda: np.array([], int))

    def corrupted_windows(self, win: int | None = None) -> np.ndarray:
        """Boolean per quality window (default 1 s): True if any artefact overlaps it."""
        win = win or int(self.fs)
        nwin = len(self.x) // win
        bad = np.zeros(nwin, bool)
        for a in self.artefacts:
            i0, i1 = int(a.start_s * self.fs), int((a.start_s + a.dur_s) * self.fs)
            bad[i0 // win : min(nwin, (i1 - 1) // win + 1)] = True
        return bad


def synth_ecg(fs=250.0, secs=120.0, hr=70.0, seed=0, noise_mv=0.02, mains_mv=0.05,
              wander_mv=0.15, artefacts: list[Artefact] | None = None, rail=2.5, pvc_rate=0.0) -> EcgRecord:
    rng = np.random.default_rng(seed)
    n = int(fs * secs)
    x = np.zeros(n)
    r_idx = []
    ectopic = []
    t = 0.6
    rr0 = 60.0 / hr
    k = 0
    while t < secs - 0.6:
        amp = 1.0 + 0.1 * np.sin(2 * np.pi * 0.25 * t) + 0.05 * rng.standard_normal()  # respiration + jitter
        r_idx.append(int(round(t * fs)))
        is_pvc = k >= 5 and rng.random() < pvc_rate
        if is_pvc:  # wide, tall, discordant T, no P wave: a crude ventricular ectopic
            ectopic.append(r_idx[-1])
        for dt, a, w in (_PVC if is_pvc else _WAVES):
            c = t + dt
            lo, hi = max(0, int((c - 5 * w) * fs)), min(n, int((c + 5 * w) * fs) + 1)
            tt = np.arange(lo, hi) / fs - c
            x[lo:hi] += amp * a * np.exp(-tt**2 / (2 * w**2))
        # HRV: respiratory sinus arrhythmia + random walk-ish jitter
        t += rr0 * (1 + 0.04 * np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.standard_normal())
        k += 1
    tt = np.arange(n) / fs
    x += wander_mv * np.sin(2 * np.pi * 0.2 * tt + rng.uniform(0, 6.28))
    x += mains_mv * np.sin(2 * np.pi * 50 * tt + rng.uniform(0, 6.28))
    x += noise_mv * rng.standard_normal(n)

    for a in artefacts or []:
        i0, i1 = int(a.start_s * fs), min(n, int((a.start_s + a.dur_s) * fs))
        m = i1 - i0
        if a.kind == "emg":  # broadband muscle noise
            x[i0:i1] += (a.amp or 0.45) * rng.standard_normal(m)
        elif a.kind == "motion":  # electrode / cable movement: big slow swings
            ph = rng.uniform(0, 6.28)
            x[i0:i1] += (a.amp or 4.0) * np.sin(2 * np.pi * 1.3 * np.arange(m) / fs + ph) * np.hanning(m)
        elif a.kind == "wander":  # slow sub-rail baseline swing (breathing / cable sway)
            x[i0:i1] += (a.amp or 1.2) * np.sin(2 * np.pi * 1.0 * np.arange(m) / fs)
        elif a.kind == "mains":
            x[i0:i1] += (a.amp or 0.9) * np.sin(2 * np.pi * 50 * np.arange(m) / fs)
        elif a.kind == "flat":  # lead off: input floats to a constant
            x[i0:i1] = 0.3 + 0.0005 * rng.standard_normal(m)
        elif a.kind == "dropout":
            x[i0:i1] = 0.0
        else:
            raise ValueError(a.kind)
    x = np.clip(x, -rail, rail)  # the ADC rails
    return EcgRecord(fs, x, np.array(r_idx), list(artefacts or []), rail, np.array(ectopic, int))


def synth_ppg(fs=100.0, secs=60.0, hr=72.0, spo2=97.0, dc_ir=100_000.0, seed=0, noise=0.0005):
    """Red/IR pair following R = (110 - SpO2)/25 exactly, so the estimator should invert it."""
    rng = np.random.default_rng(seed)
    n = int(fs * secs)
    t = np.arange(n) / fs
    f = hr / 60.0
    # asymmetric pulse: systolic upstroke + dicrotic bump
    ph = 2 * np.pi * f * t
    pulse = np.sin(ph) + 0.25 * np.sin(2 * ph - 1.0)
    pulse /= np.abs(pulse).max()
    r = (110.0 - spo2) / 25.0
    ir = dc_ir * (1 + 0.02 * pulse + noise * rng.standard_normal(n))
    red = 0.9 * dc_ir * (1 + 0.02 * r * pulse + noise * rng.standard_normal(n))
    return red, ir


def synth_emg(fs=1000.0, secs=20.0, bursts=((5.0, 1.0), (9.0, 1.5), (14.0, 0.8)), seed=0, rest_uv=8.0, active_uv=400.0):
    """Band-limited-ish EMG-like noise, in volts, with known burst windows."""
    rng = np.random.default_rng(seed)
    n = int(fs * secs)
    amp = np.full(n, rest_uv * 1e-6)
    for s, d in bursts:
        amp[int(s * fs): int((s + d) * fs)] = active_uv * 1e-6
    x = amp * rng.standard_normal(n)
    # a bit of mains pickup and low-frequency drift, as on a real rig
    t = np.arange(n) / fs
    x += 3e-6 * np.sin(2 * np.pi * 50 * t) + 20e-6 * np.sin(2 * np.pi * 0.3 * t)
    return x, [(s, s + d) for s, d in bursts]


def synth_emg_event(kind: str, start_s: float, dur_s: float, fs=1000.0, secs=12.0, seed=0) -> np.ndarray:
    """Resting EMG in ADC counts, as the sketch logs it, with one event: "burst", or an artefact, "mains", "rail" or "flat"."""
    rng = np.random.default_rng(seed)
    x = 8.0 * rng.standard_normal(int(fs * secs))
    i0, i1 = int(start_s * fs), int((start_s + dur_s) * fs)
    if kind == "burst":
        x[i0:i1] *= 25.0
    elif kind == "mains":
        x[i0:i1] += 300.0 * np.sin(2 * np.pi * 50 * np.arange(i1 - i0) / fs + rng.uniform(0, 6.28))
    elif kind == "rail":
        x[i0:i1] = 2100.0
    elif kind == "flat":
        x[i0:i1] = -900.0 + 0.3 * rng.standard_normal(i1 - i0)
    else:
        raise ValueError(kind)
    return np.clip(np.round(x + 2048), 0, 4095)
