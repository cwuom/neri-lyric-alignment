"""Metrics for word-level alignment. Prediction and reference are both line -> unit -> start second."""
from __future__ import annotations

import numpy as np


def song_metrics(ref: list[list[dict]], pred: list[list[float]]) -> dict:
    """Metrics of one song. shift is the constant offset of the whole song (median of prediction minus reference); *_c are the results with it removed.

    mae/med: mean and median start-time error in seconds; p03/p01: share of units within 0.3 / 0.1 seconds;
    line1: share of lines whose start is off by more than 1 second (the whole line is in the wrong place).
    """
    r = np.array([w["s"] for l in ref for w in l])
    p = np.array([x for l in pred for x in l], dtype=float)
    assert r.shape == p.shape, (r.shape, p.shape)
    d = p - r
    shift = float(np.median(d))
    rl = np.array([l[0]["s"] for l in ref])
    pl = np.array([l[0] for l in pred], dtype=float)
    out = {"n": len(r), "shift": shift}
    for tag, off in (("", 0.0), ("_c", shift)):
        a = np.abs(d - off)
        out |= {"mae" + tag: float(a.mean()), "med" + tag: float(np.median(a)), "p03" + tag: float((a <= .3).mean()),
                "p01" + tag: float((a <= .1).mean()), "line1" + tag: float((np.abs(pl - rl - off) > 1).mean())}
    return out


def mean_metrics(rows: list[dict]) -> dict:
    """Average over songs, every song weighted equally, so that wordy songs do not dominate."""
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
