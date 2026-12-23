"""Validation suite for the rig's DSP.

    python -m biosig_rig.validate [--mitdb-dir DIR --records 100 101 ...] [--out validation/]

Sections
  filters   Rust biquad chain vs an independent scipy implementation
  ecg_clean beat detection on clean synthetic ECG (Se / PPV / timing)
  ecg_art   artefact rejection: window flags vs injected artefacts, and the effect of gating beats
  ppg       HR and SpO2 round trip on synthetic red/IR
  emg       onset timing on synthetic bursts
  emg_art   onsets reported, taken back and left standing for bursts and artefacts that start after a good window
  mitdb     (optional) real MIT-BIH records with cardiologist annotations, if you supply them
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

from . import gating, rustcli, tune
from .metrics import beat_scores, window_mask
from .synth import Artefact, synth_ecg, synth_emg, synth_emg_event, synth_ppg


# ---------------------------------------------------------------- filters ------------------
def rbj(kind: str, fs: float, f0: float, q: float):
    """RBJ cookbook coefficients written independently of the Rust code."""
    w0 = 2 * np.pi * f0 / fs
    c, s = np.cos(w0), np.sin(w0)
    al = s / (2 * q)
    if kind == "lp":
        b, a = [(1 - c) / 2, 1 - c, (1 - c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "hp":
        b, a = [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al]
    else:
        b, a = [1, -2 * c, 1], [1 + al, -2 * c, 1 - al]
    return np.array(b) / a[0], np.array(a) / a[0]


def check_filters(fs=250.0, seed=1):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(int(fs * 30))) * 0.01 + rng.standard_normal(int(fs * 30)) * 0.1
    ev, y_rust = rustcli.run("ecg", x, dump=True, fs=fs, mains=50)
    y = x
    for kind, f0, q in (("hp", 0.5, 1 / np.sqrt(2)), ("notch", 50.0, 30.0), ("lp", 40.0, 1 / np.sqrt(2))):
        b, a = rbj(kind, fs, f0, q)
        y = signal.lfilter(b, a, y)
    err = np.abs(y - y_rust)
    return {"fs": fs, "max_abs_err": float(err.max()), "rms_err": float(np.sqrt((err**2).mean())),
            "signal_rms": float(np.sqrt((y**2).mean())), "rel_rms_err": float(np.sqrt((err**2).mean()) / np.sqrt((y**2).mean()))}


# ---------------------------------------------------------------- ECG, clean ---------------
def ecg_clean(seeds=range(5), rates=(50, 70, 100, 140), fss=(250.0, 360.0)):
    rows = []
    for fs in fss:
        for hr in rates:
            agg = dict(n_truth=0, tp=0, fn=0, fp=0)
            errs = []
            for sd in seeds:
                rec = synth_ecg(fs=fs, hr=hr, seed=sd, secs=90)
                ev = rustcli.run("ecg", rec.x, fs=fs, flat_pp=0.05, rail_lo=-rec.rail, rail_hi=rec.rail)
                s = beat_scores(rec.r_idx, rustcli.beats(ev), fs)
                for k in agg:
                    agg[k] += s[k]
                errs.append((s["timing_err_ms_mean"], s["timing_err_ms_sd"], s["timing_err_ms_p95_abs"]))
            e = np.array(errs)
            rows.append({"fs": fs, "hr": hr, **agg, "sensitivity": agg["tp"] / agg["n_truth"],
                         "ppv": agg["tp"] / max(1, agg["tp"] + agg["fp"]),
                         "timing_bias_ms": float(e[:, 0].mean()), "timing_sd_ms": float(e[:, 1].mean()),
                         "timing_p95_abs_ms": float(e[:, 2].max())})
    return rows


# ---------------------------------------------------------------- ECG, artefacts -----------
SCHEDULE = [Artefact("emg", 20, 6), Artefact("motion", 38, 5), Artefact("flat", 55, 6),
            Artefact("mains", 72, 5), Artefact("dropout", 90, 4)]


def ecg_artefacts(seeds=range(5), fs=250.0, hr=72, dilate=1):
    win = int(fs)
    per_kind = {a.kind: [] for a in SCHEDULE}
    flag_hist = {}
    clean_flags = clean_total = 0
    tot = {"ungated": dict(tp=0, fp=0, n=0), "gated": dict(tp=0, fp=0, n=0), "clean_only": dict(tp=0, fp=0, n=0)}
    dropped_fp = total_fp = 0
    for sd in seeds:
        rec = synth_ecg(fs=fs, secs=110, hr=hr, seed=sd, artefacts=SCHEDULE)
        ev = rustcli.run("ecg", rec.x, fs=fs, flat_pp=0.05, rail_lo=-rec.rail + 1e-3, rail_hi=rec.rail - 1e-3)
        q = rustcli.quality(ev)
        nwin = len(rec.x) // win
        flags = np.zeros(nwin, int)
        for w in q:
            flags[w["start"] // win] = w["flags"]
        flagged = flags != 0
        bad = rec.corrupted_windows(win)
        near_bad = bad.copy()
        near_bad[1:] |= bad[:-1]
        near_bad[:-1] |= bad[1:]
        # per-artefact: windows fully inside the artefact
        for a in SCHEDULE:
            w0 = int(np.ceil(a.start_s)); w1 = int(np.floor(a.start_s + a.dur_s))
            ws = range(w0, w1)
            per_kind[a.kind].append(float(np.mean([flagged[w] for w in ws])))
            for w in ws:
                for name in rustcli.flag_names(int(flags[w])):
                    flag_hist.setdefault(a.kind, {}).setdefault(name, 0)
                    flag_hist[a.kind][name] += 1
        ok = ~near_bad
        ok[:3] = False  # detector learning period
        clean_flags += int(flagged[ok].sum()); clean_total += int(ok.sum())

        det = rustcli.beats(ev)
        rej = flagged.copy()
        for _ in range(dilate):
            r2 = rej.copy(); r2[1:] |= rej[:-1]; r2[:-1] |= rej[1:]; rej = r2
        keep = lambda idx: ~rej[np.minimum(np.asarray(idx) // win, nwin - 1)]
        s_u = beat_scores(rec.r_idx, det, fs)
        s_g = beat_scores(rec.r_idx, det, fs, mask_fn=keep)
        s_c = beat_scores(rec.r_idx, det, fs, mask_fn=window_mask(~near_bad, win))
        for name, s in (("ungated", s_u), ("gated", s_g), ("clean_only", s_c)):
            tot[name]["tp"] += s["tp"]; tot[name]["fp"] += s["fp"]; tot[name]["n"] += s["n_truth"]
        total_fp += s_u["fp"]; dropped_fp += s_u["fp"] - s_g["fp"]
    all_truth = tot["ungated"]["n"]
    out = {name: {"se_within_scored": v["tp"] / v["n"], "ppv": v["tp"] / max(1, v["tp"] + v["fp"]),
                  "truth_beats_scored_frac": v["n"] / all_truth, **v} for name, v in tot.items()}
    return {
        "artefact_window_detection_rate": {k: float(np.mean(v)) for k, v in per_kind.items()},
        "flags_seen_by_artefact": flag_hist,
        "clean_window_false_flag_rate": clean_flags / max(1, clean_total),
        "clean_windows_evaluated": clean_total,
        "beats": out,
        "false_positive_beats_removed_by_gating": dropped_fp, "false_positive_beats_total": total_fp,
    }


def artefact_sweep(fs=250.0, seeds=range(3)):
    """How small can an artefact get before the window flags miss it, and what does that cost the beat detector?"""
    out = []
    for kind, amps in (("emg", (0.03, 0.06, 0.1, 0.2, 0.45)), ("mains", (0.1, 0.2, 0.4, 0.9))):
        for amp in amps:
            fl, w_tot, tp, fp, n = 0, 0, 0, 0, 0
            for sd in seeds:
                rec = synth_ecg(fs=fs, secs=70, seed=sd, artefacts=[Artefact(kind, 10, 50, amp)])
                ev = rustcli.run("ecg", rec.x, fs=fs, flat_pp=0.05)
                flagged = {w["start"] // int(fs): w["flags"] != 0 for w in rustcli.quality(ev)}
                ws = range(11, 59)
                fl += sum(flagged.get(w, False) for w in ws); w_tot += len(ws)
                lo, hi = 11 * fs, 59 * fs
                s = beat_scores(rec.r_idx, rustcli.beats(ev), fs, mask_fn=lambda i: (i >= lo) & (i < hi))
                tp += s["tp"]; fp += s["fp"]; n += s["n_truth"]
            out.append({"kind": kind, "amp_mv": amp, "windows_flagged": fl / w_tot,
                        "ungated_se": tp / n, "ungated_ppv": tp / max(1, tp + fp)})
    return out


def gating_section():
    """Hybrid per-beat gate vs the old +-1 window rule, with train/test split; plus ectopic and wander checks."""
    res = tune.run_synthetic()
    # ectopic beats: detected? flagged by morphology?
    fs = 250.0
    rows = []
    for sd in range(5):
        rec = synth_ecg(fs=fs, secs=120, hr=70, seed=sd, pvc_rate=0.1)
        t = gating.make_table(rec.x, rec.r_idx, fs, rec.ectopic_idx, cli_opts=dict(flat_pp=0.05))
        rows.append((t.is_tp, t.corr, t.ectopic_det, t.n_truth))
    tp = sum(int(r[0].sum()) for r in rows); n = sum(r[3] for r in rows); fp = sum(int((~r[0]).sum()) for r in rows)
    ect_c = np.concatenate([r[1][r[2]] for r in rows]); nor_c = np.concatenate([r[1][r[0] & ~r[2]] for r in rows])
    # sub-rail wander windows: do beats there stay correctly timed, and does morphology flag them?
    wrows = []
    for sd in range(5):
        rec = synth_ecg(fs=fs, secs=60, hr=70, seed=sd, artefacts=[Artefact("wander", 20, 20, 1.2)])
        t = gating.make_table(rec.x, rec.r_idx, fs, cli_opts=dict(flat_pp=0.05, rail_lo=-rec.rail + 1e-3, rail_hi=rec.rail - 1e-3))
        inw = (t.idx >= 21 * fs) & (t.idx < 39 * fs)
        wflag = [int(t.win_flags[w] != 0) for w in range(21, 39)]
        wrows.append((int(t.is_tp[inw].sum()), int((~t.is_tp[inw]).sum()), float(np.mean(t.corr[inw] < 0.8)), float(np.mean(wflag))))
    res["ectopic"] = {"pvc_rate": 0.1, "se": tp / n, "ppv": tp / max(1, tp + fp), "n_ectopic": int(len(ect_c)),
                      "ectopic_corr_median": float(np.median(ect_c)), "ectopic_frac_below_0.8": float(np.mean(ect_c < 0.8)),
                      "normal_frac_below_0.8": float(np.mean(nor_c < 0.8))}
    res["wander"] = {"tp": sum(r[0] for r in wrows), "fp": sum(r[1] for r in wrows),
                     "beats_with_corr_below_0.8": float(np.mean([r[2] for r in wrows])), "windows_flagged": float(np.mean([r[3] for r in wrows]))}
    return res


# ---------------------------------------------------------------- PPG ----------------------
def ppg(fs=100.0):
    rows = []
    for true_hr in (55, 75, 110, 150):
        for true_spo2 in (88, 94, 99):
            red, ir = synth_ppg(fs=fs, secs=60, hr=true_hr, spo2=true_spo2, seed=true_hr + true_spo2)
            ev = rustcli.run("ppg", np.c_[red, ir], fs=fs)
            last = [e for e in ev if e["type"] == "estimate"][-10:]
            hr = [e["hr_bpm"] for e in last if e["hr_bpm"] is not None]
            sp = [e["spo2"] for e in last if e["spo2"] is not None]
            rows.append({"true_hr": true_hr, "true_spo2": true_spo2,
                         "hr_est": float(np.median(hr)) if hr else None, "spo2_est": float(np.median(sp)) if sp else None,
                         "hr_err": float(np.median(hr) - true_hr) if hr else None,
                         "spo2_err": float(np.median(sp) - true_spo2) if sp else None})
    # finger off
    red, ir = synth_ppg(fs=fs, secs=20, dc_ir=300.0)
    ev = rustcli.run("ppg", np.c_[red, ir], fs=fs)
    off_flags = sorted({e["flags"] for e in ev if e["type"] == "estimate"})
    return {"rows": rows, "finger_off_flags_seen": off_flags}


# ---------------------------------------------------------------- EMG ----------------------
def emg(fs=1000.0):
    rows = []
    for sd in range(5):
        x, bursts = synth_emg(fs=fs, seed=sd)
        ev, env = rustcli.run("emg", x, dump=True, fs=fs, rest=2.0, k=5.0, flat_pp=1e-6)
        onsets = np.array([e["index"] for e in ev if e["type"] == "onset"]) / fs
        active = env[:, 1] > 0
        for s, e in bursts:
            near = onsets[(onsets > s - 0.5) & (onsets < e)]
            t_on = near[0] if len(near) else None
            idx = np.arange(int((e - 0.2) * fs), int((e + 1.0) * fs))
            off = idx[~active[idx]]
            rows.append({"seed": sd, "burst": [s, e], "onset_err_ms": None if t_on is None else (t_on - s) * 1000,
                         "offset_err_ms": None if not len(off) else (off[0] / fs - e) * 1000})
        spurious = [o for o in onsets if not any(s - 0.5 < o < e for s, e in bursts)]
        rows.append({"seed": sd, "spurious_onsets": len(spurious)})
    return rows


def emg_artefacts(fs=1000.0, starts=20):
    """One event per recording, starting at `starts` places in a quality window, as the firmware reports it."""
    rows = []
    for kind, durs in (("burst", (0.1, 0.3, 1.2)), ("mains", (0.3, 1.0, 2.5)), ("rail", (0.2, 1.0, 2.5)), ("flat", (0.3, 1.0, 2.5))):
        r = {"kind": kind, "events": 0, "unchecked": 0, "at_once": 0, "retracted": 0, "standing": 0}
        delay = []
        for dur in durs:
            for k in range(starts):
                at = 6.0 + (k + 0.5) / starts
                x = synth_emg_event(kind, at, dur, fs=fs, seed=k) - 2048
                kw = dict(fs=fs, flat_pp=4, rail_lo=5 - 2048, rail_hi=4090 - 2048)
                r["unchecked"] += len([e for e in rustcli.run("emg", x, **kw) if e["type"] == "onset"])
                ev = rustcli.run("emg", x, onsets="checked", **kw)
                standing, retracted = rustcli.onsets(ev)
                shown = [e for e in ev if e["type"] == "onset"]
                r["events"] += 1
                r["at_once"] += sum(e["emitted_at"] == e["index"] for e in shown)
                r["retracted"] += len(retracted)
                r["standing"] += len(standing)
                delay += [1000 * (e["emitted_at"] / fs - at) for e in shown if e["index"] in standing]
        r["delay_ms_median"] = float(np.median(delay)) if delay else None
        r["delay_ms_max"] = float(np.max(delay)) if delay else None
        rows.append(r)
    return rows


# ---------------------------------------------------------------- MIT-BIH (optional) --------
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")


def load_wfdb_record(path: str, record: str):
    """Load channel 0 (usually MLII) in mV plus beat annotations. Works for any local WFDB record."""
    import wfdb
    rec = wfdb.rdrecord(str(Path(path) / record), channels=[0])
    ann = wfdb.rdann(str(Path(path) / record), "atr")
    keep = np.array([s in BEAT_SYMBOLS for s in ann.symbol])
    return rec.p_signal[:, 0], np.asarray(ann.sample)[keep], float(rec.fs)


def flutter_segments(symbols, samples) -> list[tuple[float, float]]:
    """(first, last) sample of each ventricular flutter/fibrillation episode, from its `[` and `]` annotations.

    Single beats are not annotated inside one, so there is nothing to score detections against. AAMI EC57 leaves
    these episodes out of beat-by-beat comparison. One that is never closed runs to the end of the record.
    """
    out, start = [], None
    for sym, i in zip(symbols, samples):
        if sym == "[" and start is None:
            start = int(i)
        elif sym == "]" and start is not None:
            out.append((start, int(i)))
            start = None
    if start is not None:
        out.append((start, np.inf))
    return out


def load_flutter_segments(path: str, record: str):
    import wfdb
    ann = wfdb.rdann(str(Path(path) / record), "atr")
    return flutter_segments(ann.symbol, ann.sample)


def mitdb(path: str, records):
    rows = []
    for r in records:
        x, truth, fs = load_wfdb_record(path, r)
        ev = rustcli.run("ecg", x, fs=fs, flat_pp=0.05)
        flutter = load_flutter_segments(path, r)
        s = beat_scores(truth, rustcli.beats(ev), fs, exclude=flutter)
        flutter_s = sum(min(b, len(x) - 1) - a for a, b in flutter) / fs
        flagged = sum(1 for w in rustcli.quality(ev) if w["flags"])
        rows.append({"record": r, "fs": fs, **s, "flutter_excluded_s": flutter_s, "windows_flagged": flagged, "windows": len(rustcli.quality(ev))})
    return rows


def keep_earlier_mitdb(out: Path, rows: list) -> tuple[list, list]:
    """Add the records of the results already in `out` that were not run this time. Returns (rows, kept names)."""
    path = out / "results.json"
    earlier = json.loads(path.read_text()).get("mitdb", []) if path.exists() else []
    done = {r["record"] for r in rows}
    kept = [r for r in earlier if r["record"] not in done]
    return sorted(rows + kept, key=lambda r: r["record"]), [r["record"] for r in kept]


# ---------------------------------------------------------------- driver -------------------
def to_md(res: dict) -> str:
    L = ["# Validation report", "",
         "Synthetic sections check the pipeline against known ground truth; they are a regression test, not clinical validation.", ""]
    f = res["filters"]
    L += ["## Filters vs independent scipy implementation", "",
          f"max |error| {f['max_abs_err']:.2e}, relative RMS error {f['rel_rms_err']:.2e} (float32 Rust vs float64 scipy).", ""]
    L += ["## ECG beat detection, clean synthetic (150 ms tolerance, first 3 s excluded)", "",
          "| fs | HR | beats | Se | PPV | timing bias ms | timing sd ms | p95 abs ms |", "|---|---|---|---|---|---|---|---|"]
    for r in res["ecg_clean"]:
        L.append(f"| {r['fs']:.0f} | {r['hr']} | {r['n_truth']} | {r['sensitivity']:.4f} | {r['ppv']:.4f} | {r['timing_bias_ms']:+.1f} | {r['timing_sd_ms']:.1f} | {r['timing_p95_abs_ms']:.1f} |")
    a = res["ecg_artefacts"]
    L += ["", "## ECG artefact rejection (synthetic, injected artefacts)", "", "Fraction of fully-contaminated 1 s windows flagged:", ""]
    for k, v in a["artefact_window_detection_rate"].items():
        L.append(f"- {k}: {v:.2f}  (flags raised: {a['flags_seen_by_artefact'].get(k, {})})")
    L += ["", f"False-flag rate on clean windows: {a['clean_window_false_flag_rate']:.3f} over {a['clean_windows_evaluated']} windows.", "",
          "| beats scored | Se within scored beats | PPV | share of all true beats scored | TP | FP |", "|---|---|---|---|---|---|"]
    for k, v in a["beats"].items():
        L.append(f"| {k} | {v['se_within_scored']:.3f} | {v['ppv']:.3f} | {v['truth_beats_scored_frac']:.2f} | {v['tp']} | {v['fp']} |")
    L += ["", f"Gating removed {a['false_positive_beats_removed_by_gating']} of {a['false_positive_beats_total']} false-positive beats.", ""]
    L += ["", "### Artefact amplitude sweep (48 s of continuous artefact over a 72 bpm ECG; R wave = 1 mV)", "",
          "| artefact | amp mV | windows flagged | beat Se (no gating) | beat PPV (no gating) |", "|---|---|---|---|---|"]
    for r in res["artefact_sweep"]:
        L.append(f"| {r['kind']} | {r['amp_mv']} | {r['windows_flagged']:.2f} | {r['ungated_se']:.3f} | {r['ungated_ppv']:.3f} |")
    L += [""]
    g = res["gating"]
    L += ["## Per-beat gating (held-out synthetic records with random artefact mixes)", "",
          "Objective J = (kept TP - 5 x kept FP) / true beats. Thresholds tuned on seeds 100-109, scored on seeds 0-9.", "",
          "| policy | true beats kept | PPV | J |", "|---|---|---|---|"]
    for name, k in (("none", "test_ungated"), ("window +-1 (v1 rule)", "test_default_window_pm1"),
                    ("hybrid, default thresholds (c=0.8/0.9)", "test_default_hybrid"), ("hybrid, tuned", "test_tuned")):
        v = g[k]; L.append(f"| {name} | {v['retained']:.3f} | {v['ppv']:.4f} | {v['J']:.3f} |")
    ch = g["chosen"]
    dj = g["test_tuned"]["J"] - g["test_default_hybrid"]["J"]
    edge = g.get("chosen_at_grid_edge") or []
    L += ["", f"Tuned choice: hf_max {ch['hf_max']}, mains_max {ch['mains_max']}, c {ch['c']}, c_strict {ch['c_strict']}. "
              f"Gain over default thresholds on the held-out set: {dj:+.3f} J. "
              + (f"Parameters on the boundary of the search grid: {', '.join(edge)}, so the objective is nearly flat there and the tuned values are not adopted. " if edge else "")
              + "Tuned on synthetic data only.", ""]
    e, w = g["ectopic"], g["wander"]
    L += [f"Ectopic beats (10 % PVC-like, {e['n_ectopic']} beats): detection Se {e['se']:.3f}, PPV {e['ppv']:.3f}; "
          f"{e['ectopic_frac_below_0.8']:.0%} of ectopic beats have corr < 0.8 vs {e['normal_frac_below_0.8']:.1%} of normal beats "
          f"(median ectopic corr {e['ectopic_corr_median']:.2f}).", "",
          f"Sub-rail 1.2 mV / 1 Hz baseline wander (18 s x 5 records): window flags raised in {w['windows_flagged']:.0%} of windows; "
          f"{w['beats_with_corr_below_0.8']:.0%} of beats have corr < 0.8; beat timing stays correct (TP {w['tp']}, FP {w['fp']}).", ""]
    p = res["ppg"]
    L += ["## PPG round trip (synthetic red/IR, R = (110 - SpO2)/25)", "", "| true HR | true SpO2 | HR est | SpO2 est |", "|---|---|---|---|"]
    for r in p["rows"]:
        L.append(f"| {r['true_hr']} | {r['true_spo2']} | {r['hr_est'] and round(r['hr_est'], 1)} | {r['spo2_est'] and round(r['spo2_est'], 1)} |")
    L += ["", f"Finger-off flags seen: {p['finger_off_flags_seen']} (1 = FINGER_OFF).", ""]
    em = [r for r in res["emg"] if "onset_err_ms" in r]
    on = [r["onset_err_ms"] for r in em if r["onset_err_ms"] is not None]
    of = [r["offset_err_ms"] for r in em if r["offset_err_ms"] is not None]
    L += ["## EMG bursts (synthetic)", "",
          f"Onset error: median {np.median(on):.0f} ms, max {np.max(on):.0f} ms over {len(on)}/{len(em)} bursts detected. "
          f"Offset error: median {np.median(of):.0f} ms, max {np.max(of):.0f} ms. "
          f"Spurious onsets: {sum(r.get('spurious_onsets', 0) for r in res['emg'])}.", ""]
    L += ["### Onset check (one event per recording, after a good quality window)", "",
          "`unchecked` counts threshold crossings. The rest is what the firmware sends: onsets at once, then a verdict 0.36 s after each.", "",
          "| event | recordings | unchecked | at once | retracted | standing | report after start, median / max ms |", "|---|---|---|---|---|---|---|"]
    for r in res["emg_artefacts"]:
        delay = "-" if r["delay_ms_median"] is None else f"{r['delay_ms_median']:.0f} / {r['delay_ms_max']:.0f}"
        L.append(f"| {r['kind']} | {r['events']} | {r['unchecked']} | {r['at_once']} | {r['retracted']} | {r['standing']} | {delay} |")
    L += [""]
    if "mitdb" in res:
        L += ["## MIT-BIH (real data)", ""]
        if res.get("mitdb_not_rerun"):
            L += [f"Kept from an earlier run, not repeated with this one: {', '.join(res['mitdb_not_rerun'])}.", ""]
        L += [f"Ventricular flutter, excluded from scoring as in AAMI EC57: record {r['record']}, {r['flutter_excluded_s']:.0f} s."
              for r in res["mitdb"] if r.get("flutter_excluded_s")] + [""]
        L += ["| record | beats | Se | PPV | FP | FN | windows flagged |", "|---|---|---|---|---|---|---|"]
        for r in res["mitdb"]:
            L.append(f"| {r['record']} | {r['n_truth']} | {r['sensitivity']:.4f} | {r['ppv']:.4f} | {r['fp']} | {r['fn']} | {r['windows_flagged']}/{r['windows']} |")
    else:
        L += ["## MIT-BIH (real data)", "", "Not run: no local WFDB records supplied (`--mitdb-dir`)."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mitdb-dir")
    ap.add_argument("--records", nargs="*", default=["100", "101", "103", "105", "106", "108", "109", "111", "112", "113"])
    ap.add_argument("--out", default="validation")
    a = ap.parse_args(argv)
    res = {"filters": check_filters(), "ecg_clean": ecg_clean(), "ecg_artefacts": ecg_artefacts(), "artefact_sweep": artefact_sweep(), "gating": gating_section(), "ppg": ppg(), "emg": emg(), "emg_artefacts": emg_artefacts()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, kept = keep_earlier_mitdb(out, mitdb(a.mitdb_dir, a.records) if a.mitdb_dir else [])
    if rows:
        res["mitdb"] = rows
        res["mitdb_not_rerun"] = kept
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "report.md").write_text(to_md(res))
    print(to_md(res))


if __name__ == "__main__":
    main()
