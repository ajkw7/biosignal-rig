"""Beat-gating policies and the machinery to score and tune them.

A *policy* decides which detected beats to keep, using the per-beat template correlation (`corr`)
and the 1 s window flags. Scoring uses the detector's own TP/FP labels against ground truth:

    J = (kept_TP - lam * kept_FP) / N_truth          (lam = 5: one false beat costs five true ones)

so a policy is rewarded for keeping true beats and penalised more heavily for keeping false ones.
Tune on one set of records and report on a different set; reporting the tuning score is optimism.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import rustcli
from .metrics import match_beats
from .synth import Artefact, synth_ecg

HARD = 1 | 2 | 64  # FLAT | SATURATED | LEAD_OFF: nothing downstream of these can be trusted


@dataclass
class Table:
    """Everything a policy needs about one record, computed once."""
    idx: np.ndarray
    corr: np.ndarray
    is_tp: np.ndarray
    win_flags: np.ndarray
    win: int
    n_truth: int
    ectopic_det: np.ndarray  # detections that match an annotated ectopic beat
    hf_ratio: np.ndarray | None = None
    mains_frac: np.ndarray | None = None


def make_table(x, truth, fs, ectopic=(), skip_s=3.0, cli_opts=None) -> Table:
    ev = rustcli.run("ecg", x, fs=fs, **(cli_opts or {}))
    beats = [e for e in ev if e["type"] == "beat"]
    idx = np.array([b["index"] for b in beats], int)
    corr = np.array([b["corr"] for b in beats], float)
    win = int(fs)
    nwin = len(x) // win + 1
    flags = np.zeros(nwin, int)
    hf_ratio = np.zeros(nwin, float)
    mains_frac = np.zeros(nwin, float)
    for w in rustcli.quality(ev):
        wi = w["start"] // win
        flags[wi] = w["flags"]
        hf_ratio[wi] = w["hf_ratio"]
        mains_frac[wi] = w["mains_frac"]
    lo = int(skip_s * fs)
    truth = np.asarray(truth)
    truth = truth[truth >= lo]
    sel = idx >= lo
    idx, corr = idx[sel], corr[sel]
    pairs, _, _ = match_beats(truth, idx, int(0.150 * fs))
    matched = {d for _, d in pairs}
    is_tp = np.array([i in matched for i in idx])
    ect = np.zeros(len(idx), bool)
    if len(ectopic):
        et = np.asarray(ectopic)
        ect = np.array([bool(np.any(np.abs(et - i) <= int(0.150 * fs))) for i in idx])
    return Table(idx, corr, is_tp, flags, win, len(truth), ect, hf_ratio=hf_ratio, mains_frac=mains_frac)


def with_thresholds(t: Table, hf_max: float, mains_max: float) -> Table:
    """Recompute NOISY (4) and MAINS (8) window flags in memory without re-running rig-cli."""
    if t.hf_ratio is None or t.mains_frac is None:
        return t
    base = t.win_flags & ~(4 | 8)
    non_flat = (base & 1) == 0
    wf = base.copy()
    wf[non_flat & (t.hf_ratio > hf_max)] |= 4
    wf[non_flat & (t.mains_frac > mains_max)] |= 8
    return Table(t.idx, t.corr, t.is_tp, wf, t.win, t.n_truth, t.ectopic_det, t.hf_ratio, t.mains_frac)


def keep(policy: str, t: Table, c: float = 0.8, c_strict: float = 0.9) -> np.ndarray:
    w = np.minimum(t.idx // t.win, len(t.win_flags) - 1)
    own = t.win_flags[w]
    if policy == "none":
        return np.ones(len(t.idx), bool)
    if policy == "window_pm1":  # the first-version rule: drop beats in/adjacent to any flagged window
        f = t.win_flags != 0
        d = f.copy(); d[1:] |= f[:-1]; d[:-1] |= f[1:]
        return ~d[w]
    if policy == "corr":
        return t.corr >= c
    if policy == "hybrid":  # hard flags always reject; any other flag demands a stricter morphology match
        ok = (own & HARD) == 0
        need = np.where(own != 0, c_strict, c)
        return ok & (t.corr >= need)
    raise ValueError(policy)


def score(tables: list[Table], policy: str, lam: float = 5.0, **kw) -> dict:
    tp = fp = n = ect_kept = ect_total = 0
    for t in tables:
        k = keep(policy, t, **kw)
        tp += int((k & t.is_tp).sum()); fp += int((k & ~t.is_tp).sum()); n += t.n_truth
        ect_total += int(t.ectopic_det.sum()); ect_kept += int((k & t.ectopic_det).sum())
    return {"kept_tp": tp, "kept_fp": fp, "n_truth": n, "retained": tp / max(1, n),
            "ppv": tp / max(1, tp + fp), "J": (tp - lam * fp) / max(1, n),
            "ectopic_kept": ect_kept, "ectopic_total": ect_total}


# ------------------------------------------------------------------ random artefact schedules
_RANGES = {"emg": (0.05, 0.6), "motion": (1.5, 5.0), "mains": (0.1, 1.0), "wander": (0.5, 2.0), "flat": (0, 0), "dropout": (0, 0)}


def random_record(seed: int, fs=250.0, secs=120.0, hr=None, n_art=6, pvc_rate=0.0):
    rng = np.random.default_rng(10_000 + seed)
    arts, t = [], 8.0
    for _ in range(n_art):
        kind = rng.choice(list(_RANGES))
        lo, hi = _RANGES[kind]
        amp = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if hi else None
        dur = float(rng.uniform(3, 8))
        arts.append(Artefact(kind, t, dur, amp))
        t += dur + rng.uniform(6, 12)
        if t > secs - 10:
            break
    return synth_ecg(fs=fs, secs=secs, hr=hr or float(rng.uniform(55, 100)), seed=seed, artefacts=arts, pvc_rate=pvc_rate)


def tables_for(seeds, fs=250.0, cli_opts=None, **rec_kw):
    out = []
    for s in seeds:
        rec = random_record(s, fs=fs, **rec_kw)
        opts = dict(flat_pp=0.05, rail_lo=-rec.rail + 1e-3, rail_hi=rec.rail - 1e-3)
        opts.update(cli_opts or {})
        out.append(make_table(rec.x, rec.r_idx, fs, rec.ectopic_idx, cli_opts=opts))
    return out


C_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
CS_GRID = (0.6, 0.8, 0.9, 0.95, 0.98)
HF_GRID = (0.1, 0.15, 0.2, 0.35, 0.5)
MAINS_GRID = (0.02, 0.05, 0.1, 0.15, 0.25, 0.4)


def at_edge(choice: dict) -> list[str]:
    """Names of tuned parameters that landed on the boundary of their search grid (search may be too narrow)."""
    g = {"hf_max": HF_GRID, "mains_max": MAINS_GRID, "c": C_GRID, "c_strict": CS_GRID}
    return [k for k, grid in g.items() if choice[k] in (grid[0], grid[-1])]


def grid_best(tables, lam=5.0):
    best = None
    for c in C_GRID:
        for cs in CS_GRID:
            if cs < c:
                continue
            s = score(tables, "hybrid", lam=lam, c=c, c_strict=cs)
            if best is None or s["J"] > best[0]["J"]:
                best = (s, {"c": c, "c_strict": cs})
    return best
