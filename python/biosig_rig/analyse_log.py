"""Analyse a raw log from the rig: timing health first, then the Rust pipeline.

    python -m biosig_rig.analyse_log run.csv --mode ecg --fs 250

Input is the CSV written by log_serial.py: `t_us,value` (ecg/emg) or `t_us,red,ir` (ppg).
The events log_serial.py wrote beside it (`run.csv.events`) are used if the file is there: lead-off in ecg mode, and the
onsets the sketch reported or took back in emg mode.
Timing problems (late ticks, serial drops) are reported before any DSP because they silently
corrupt every filter downstream.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import gating, rustcli


def unwrap_t_us(t_us: np.ndarray) -> np.ndarray:
    """Unwrap 32-bit microsecond rollover if present, returning int64 timestamps."""
    t = np.asarray(t_us, dtype=np.int64)
    if len(t) < 2:
        return t
    dt = np.diff(t)
    wrap_mask = dt < -(1 << 31)
    if np.any(wrap_mask):
        offsets = np.zeros(len(t), dtype=np.int64)
        offsets[1:] = np.cumsum(wrap_mask.astype(np.int64)) * (1 << 32)
        t = t + offsets
    return t


def find_gaps(t: np.ndarray, fs: float, span: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Where samples are missing: rows `i` with a gap between `i` and `i + 1`, and how many are missing there.

    `t` is in us, unwrapped. The firmware stamps the actual read, so one late read also makes a long interval, but
    the reads after it are back on schedule. Missing samples delay every later read. The two are told apart by
    comparing the earliest read, relative to a uniform schedule, among the `span` samples on each side.
    """
    period = 1e6 / fs
    dt = np.diff(t) / period
    lag = (t - t[0]) / period - np.arange(len(t))
    rows, missing = [], []
    for i in np.flatnonzero(dt > 1.5):
        shift = lag[i + 1 : i + 1 + span].min() - lag[max(0, i + 1 - span) : i + 1].min()
        n = min(int(np.round(shift)), int(np.round(dt[i] - 1)))
        if n >= 1:
            rows.append(i)
            missing.append(n)
    return np.array(rows, int), np.array(missing, int)


def timing_report(t_us: np.ndarray, fs: float) -> dict:
    t = unwrap_t_us(t_us)
    if len(t) < 2:
        return {
            "samples": int(len(t)),
            "duration_s": 0.0,
            "effective_fs": float(fs),
            "jitter_sd_us": 0.0,
            "gaps": 0,
            "missing_samples_est": 0,
            "worst_gap_ms": 0.0,
        }
    dt = np.diff(t) / 1e6
    gaps, missing = find_gaps(t, fs)
    med_dt = float(np.median(dt))
    return {
        "samples": int(len(t)),
        "duration_s": float((t[-1] - t[0]) / 1e6),
        "effective_fs": float(1.0 / med_dt) if med_dt > 0 else float(fs),
        "jitter_sd_us": float(dt.std() * 1e6),
        "gaps": len(gaps),
        "missing_samples_est": int(missing.sum()),
        "worst_gap_ms": float(dt.max() * 1e3),
    }


def _apply_leadoff_events(events_path: str, t_us: np.ndarray, flags: np.ndarray, win: int) -> None:
    """Parse `L,<t_us>,<0|1>` lines from `.events` and OR LEAD_OFF (64) into overlapping windows."""
    p = Path(events_path)
    if not p.exists() or len(t_us) == 0:
        return
    t = unwrap_t_us(t_us)
    intervals = []
    start_us = None
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 3 and parts[0] == "L":
            try:
                ts = int(float(parts[1]))
                state = int(parts[2])
            except ValueError:
                continue
            if state != 0 and start_us is None:
                start_us = ts
            elif state == 0 and start_us is not None:
                intervals.append((start_us, ts))
                start_us = None
    if start_us is not None:
        intervals.append((start_us, int(t[-1]) + 1))
    for lo_s, lo_e in intervals:
        i0 = int(np.searchsorted(t, lo_s, side="left"))
        i1 = int(np.searchsorted(t, lo_e, side="right"))
        if i1 > i0:
            w0 = min(i0 // win, len(flags) - 1)
            w1 = min((i1 - 1) // win, len(flags) - 1)
            flags[w0 : w1 + 1] |= 64


def device_onsets(text: str) -> tuple[list[int], list[int], list[int]]:
    """(confirmed, retracted, unchecked) EMG onsets the sketch reported, from its `O,<index>` and `V,<index>,<0|1>` lines.

    Unchecked ones have no verdict: the log ended first, or an older sketch that sends none wrote it."""
    found, verdict = set(), {}
    for line in text.splitlines():
        parts = line.strip().split(",")
        if parts[0] == "O" and len(parts) == 2 and parts[1].isdecimal():
            found.add(int(parts[1]))
        elif parts[0] == "V" and len(parts) == 3 and parts[1].isdecimal() and parts[2] in ("0", "1"):
            verdict[int(parts[1])] = parts[2] == "1"
            found.add(int(parts[1]))  # its O line may have been lost
    return ([i for i in sorted(found) if verdict.get(i)], [i for i in sorted(found) if verdict.get(i) is False],
            [i for i in sorted(found) if i not in verdict])


def device_rows(text: str, win: int):
    """Function from the sketch's sample index to the row of the log, or None if the log does not tell.

    The two differ by the samples sent before logging began or lost on the way. `log_serial` writes `#ROW,<rows so far>`
    before each `Q,<window start>,<flags>` line. Older logs lack it; their rows are known only if they start with the
    first window."""
    anchors, first_q, rows = [], None, None
    for line in text.splitlines():
        parts = line.strip().split(",")
        if parts[0] == "Q" and len(parts) == 3 and parts[1].isdecimal() and int(parts[1]) % win == 0:
            start = int(parts[1])
            first_q = start if first_q is None else first_q
            if rows:
                anchors.append((start + win, start + win - rows))  # (samples so far, samples missing from the log)
        rows = int(parts[1]) if parts[0] == "#ROW" and len(parts) == 2 and parts[1].isdecimal() else None
    if not anchors:
        return None if first_q else lambda i: i

    def row(i: int) -> int:
        return i - next((missing for sent, missing in reversed(anchors) if sent <= i), anchors[0][1])

    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--mode", choices=["ecg", "emg", "ppg"], required=True)
    ap.add_argument("--fs", type=float, required=True)
    ap.add_argument("--mains", type=float, default=50.0)
    ap.add_argument("--flat-pp", type=float, default=None, help="in the log's units (ADC counts)")
    ap.add_argument("--policy", choices=["hybrid", "corr", "window_pm1", "none"], default="hybrid",
                    help="beat gating: hybrid (default) keeps morphology-clean beats; 'none' is fine for heart rate alone, since beats under slow wander are still timed correctly")
    ap.add_argument("--rail-lo", type=float, default=5)
    ap.add_argument("--rail-hi", type=float, default=4090)
    ap.add_argument("--cal-a", type=float, default=110.0)
    ap.add_argument("--cal-b", type=float, default=25.0)
    ap.add_argument("--events", default=None,
                    help="file with the sketch's event lines: lead-off (L), onsets and their verdicts (O, V) (default: LOG.events, if it exists)")
    ap.add_argument("--no-events", action="store_true", help="ignore LOG.events")
    a = ap.parse_args(argv)
    if a.events and a.no_events:
        ap.error("--events and --no-events exclude each other")
    if a.events and not Path(a.events).is_file():
        ap.error(f"no such events file: {a.events}")
    events = None if a.no_events else a.events or f"{a.log}.events"
    if events and not Path(events).is_file():
        events = None

    d = np.loadtxt(a.log, delimiter=",", comments="#", ndmin=2)
    if d.size == 0:
        print("empty log")
        return
    t, v = unwrap_t_us(d[:, 0]), d[:, 1:]
    tr = timing_report(t, a.fs)
    print("timing:", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in tr.items()})
    if tr["gaps"] or abs(tr["effective_fs"] - a.fs) / a.fs > 0.02:
        print("WARNING: sampling is not uniform at the nominal rate; filter output and beat timing are suspect.")

    if a.mode == "ppg":
        ev = rustcli.run("ppg", v[:, :2], fs=a.fs, cal_a=a.cal_a, cal_b=a.cal_b)
        est = [e for e in ev if e["type"] == "estimate"]
        ok = [e for e in est if e["flags"] == 0]
        if est:
            print(f"{len(ok)}/{len(est)} seconds clean; last: {est[-1]}")
        else:
            print("0/0 seconds clean (recording shorter than 1 s)")
        return
    x = v[:, 0] - 2048.0  # ESP32 mid-scale
    kw = dict(
        fs=a.fs,
        mains=a.mains,
        rail_lo=a.rail_lo - 2048,
        rail_hi=a.rail_hi - 2048,
        flat_pp=a.flat_pp if a.flat_pp is not None else (6 if a.mode == "ecg" else 4),
    )
    ev = rustcli.run(a.mode, x, **kw, **({"onsets": "checked"} if a.mode == "emg" else {}))
    if a.mode == "emg" and ev[-1]["threshold"] > 1e30:
        print("WARNING: no window was good enough to learn the resting level from; onsets below are not checked for artefacts.")
        ev = rustcli.run(a.mode, x, **kw)
    q = rustcli.quality(ev)
    win = max(1, int(a.fs))
    nwin = len(x) // win + 1
    flags = np.zeros(nwin, int)
    for w in q:
        wi = w["start"] // win
        if wi < nwin:
            flags[wi] = w["flags"]
    gaps = find_gaps(t, a.fs)[0]
    for gi in gaps:
        wi = min(int(gi) // win, nwin - 1)
        flags[wi] |= 16  # mark timing-gap window as MOTION
    if events:
        print(f"events: {events}")
        _apply_leadoff_events(events, t, flags, win)

    bad_idx = np.flatnonzero(flags)
    print(f"quality: {len(bad_idx)}/{max(len(q), len(bad_idx))} one-second windows flagged")
    for wi in bad_idx[:20]:
        print(f"  t={(t[min(wi * win, len(t) - 1)] - t[0]) / 1e6:7.1f}s  {rustcli.flag_names(int(flags[wi]))}")
    if a.mode == "ecg":
        beats = [e for e in ev if e["type"] == "beat"]
        b = np.array([e["index"] for e in beats], int)
        tb = gating.Table(b, np.array([e["corr"] for e in beats]), np.zeros(len(b), bool), flags, win, 0, np.zeros(len(b), bool))
        kmask = gating.keep(a.policy, tb)  # hybrid: hard flags reject; other flags need corr>=0.9; else corr>=0.8
        # RR only between CONSECUTIVE detected beats that were both kept: an RR spanning a rejected beat is 2x too long
        both = kmask[1:] & kmask[:-1]
        # Beat indexes count logged rows, so times come from t_us. The R peak next to a gap may itself be missing
        # or shifted by the filters, so an interval with a gap in it is not used at all.
        raw_rr = np.diff(t[b]) / 1e6
        no_gap = np.diff(np.searchsorted(gaps, b)) == 0
        valid_rr = both & no_gap & (raw_rr > 0.3) & (raw_rr < 2.0)
        rr = raw_rr[valid_rr]
        print(f"beats: {len(b)} detected, {int(kmask.sum())} kept (policy '{a.policy}'), {len(rr)} usable RR intervals")
        if len(rr):
            adj_diff = np.diff(raw_rr)[valid_rr[:-1] & valid_rr[1:]] if len(raw_rr) >= 2 else np.array([])
            rmssd_str = f"{np.sqrt(np.mean(adj_diff ** 2)) * 1000:.0f} ms" if len(adj_diff) else "n/a"
            print(f"HR (gated): median {60 / np.median(rr):.1f} bpm; RMSSD {rmssd_str}")
    else:
        def times(idx):
            return [round(float(t[i] - t[0]) / 1e6, 2) for i in idx if 0 <= i < len(t)]

        standing, retracted = rustcli.onsets(ev)
        print("onsets at s:", times(standing))
        if retracted:
            print("retracted as artefacts, at s:", times(retracted))
        if events:
            text = Path(events).read_text(encoding="utf-8", errors="ignore")
            confirmed, retracted, unchecked = device_onsets(text)
            row = device_rows(text, win)
            if row is None:
                print("NOTE: logging began after the board started, and this log does not say how long after; on-device "
                      "times are counted from the start of the board.")

            def device_times(idx):
                return [round(i / a.fs, 2) for i in idx] if row is None else times(map(row, idx))

            print("on-device onsets at s:", device_times(sorted(confirmed + unchecked)))
            if retracted:
                print("retracted on the device, at s:", device_times(retracted))


if __name__ == "__main__":
    main()
