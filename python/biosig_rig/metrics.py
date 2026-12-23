"""Beat-matching metrics in the style of ANSI/AAMI EC57 (150 ms tolerance, one-to-one matching)."""
from __future__ import annotations

import numpy as np


def match_beats(truth: np.ndarray, det: np.ndarray, tol: int):
    """Greedy one-to-one match of sorted indices. Returns (tp pairs, fn truth idx, fp det idx)."""
    truth, det = np.sort(truth), np.sort(det)
    used = np.zeros(len(det), bool)
    pairs, fn = [], []
    for t in truth:
        j = int(np.searchsorted(det, t))
        cand = []
        l = j - 1
        while l >= 0 and t - det[l] <= tol:
            if not used[l]:
                cand.append(l)
                break
            l -= 1
        r = j
        while r < len(det) and det[r] - t <= tol:
            if not used[r]:
                cand.append(r)
                break
            r += 1
        if cand:
            k = min(cand, key=lambda k: abs(det[k] - t))
            used[k] = True
            pairs.append((t, det[k]))
        else:
            fn.append(t)
    fp = det[~used]
    return pairs, np.array(fn, int), fp


def beat_scores(truth, det, fs, tol_s=0.150, skip_s=3.0, mask_fn=None, exclude=()):
    """Se / PPV / timing error. `skip_s` drops the detector's 2 s learning period.
    `mask_fn(idx) -> bool array` optionally restricts scoring to indices where it is True.
    `exclude` lists (first, last) index ranges in which neither beats nor false detections are counted. A detection
    just inside one may still match a beat just outside it."""
    tol = int(tol_s * fs)
    lo = int(skip_s * fs)
    truth = np.asarray(truth)
    det = np.asarray(det)
    truth = truth[truth >= lo]
    det = det[det >= lo]
    if mask_fn is not None:
        truth = truth[mask_fn(truth)]
        det = det[mask_fn(det)]
    for a, b in exclude:
        truth = truth[(truth < a) | (truth > b)]
    pairs, fn, fp = match_beats(truth, det, tol)
    for a, b in exclude:
        fp = fp[(fp < a) | (fp > b)]
    tp = len(pairs)
    err = np.array([(d - t) / fs * 1000 for t, d in pairs]) if pairs else np.array([0.0])
    return {
        "n_truth": int(len(truth)), "tp": tp, "fn": int(len(fn)), "fp": int(len(fp)),
        "sensitivity": tp / max(1, len(truth)), "ppv": tp / max(1, tp + len(fp)),
        "timing_err_ms_mean": float(err.mean()), "timing_err_ms_sd": float(err.std()),
        "timing_err_ms_p95_abs": float(np.percentile(np.abs(err), 95)),
    }


def window_mask(bad_windows: np.ndarray, win: int):
    """Return mask_fn(idx)->True for sample indices that fall in windows marked True in `bad_windows`."""
    def f(idx):
        w = np.minimum(np.asarray(idx) // win, len(bad_windows) - 1)
        return bad_windows[w]
    return f
