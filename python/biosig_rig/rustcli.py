"""Thin wrapper around the Rust `rig-cli` binary."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_BIN = ROOT / "target" / "release" / ("rig-cli.exe" if os.name == "nt" else "rig-cli")
if os.name == "nt" and not _DEFAULT_BIN.exists():
    _ALT = ROOT / "target" / "release" / "rig-cli"
    if _ALT.exists():
        _DEFAULT_BIN = _ALT
BIN = Path(os.environ.get("RIG_CLI", _DEFAULT_BIN))

FLAG_NAMES = {1: "FLAT", 2: "SATURATED", 4: "NOISY", 8: "MAINS", 16: "MOTION", 32: "EXCURSION", 64: "LEAD_OFF"}
PPG_FLAG_NAMES = {1: "FINGER_OFF", 2: "SATURATED", 4: "LOW_PERFUSION", 8: "IRREGULAR", 16: "LOW_CORR"}


def flag_names(f: int) -> list[str]:
    return [n for bit, n in FLAG_NAMES.items() if f & bit]


def run(mode: str, data: np.ndarray, dump: bool = False, **opts):
    """Run the CLI on `data` (1-D, or Nx2 for ppg).

    Returns `events` (decoded JSON lines), or `(events, dumped)` when `dump=True`, where `dumped`
    is the filtered ECG (ecg mode) or the `envelope,active` table (emg mode) as an ndarray.
    """
    if not BIN.exists():
        raise FileNotFoundError(f"{BIN} not built: run `cargo build --release -p biosig-cli`")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "in.csv"
        np.savetxt(p, data, delimiter=",", fmt="%.9g")
        args = [str(BIN), mode]
        for k, v in opts.items():
            if v is not None:
                args += [f"--{k.replace('_', '-')}", str(v)]
        dpath = Path(d) / "dump.csv"
        if dump:
            args += ["--dump-filtered" if mode == "ecg" else "--env-out", str(dpath)]
        args.append(str(p))
        r = subprocess.run(args, capture_output=True, text=True, check=True)
        events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        if dump:
            return events, np.loadtxt(dpath, delimiter=",")
        return events


def beats(events):
    return np.array([e["index"] for e in events if e["type"] == "beat"], dtype=int)


def onsets(events):
    """(standing, retracted) EMG onset indexes in time order, from a run with `onsets="checked"`.

    An onset without a verdict (the recording ended first) stands."""
    bad = {e["index"] for e in events if e["type"] == "verdict" and not e["ok"]}
    found = sorted(e["index"] for e in events if e["type"] == "onset")
    return [i for i in found if i not in bad], [i for i in found if i in bad]


def quality(events):
    return [e for e in events if e["type"] == "quality"]
