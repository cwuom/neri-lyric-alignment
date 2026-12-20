"""The teacher when the text is known: ZIPA listens frame by frame, then the pronunciations of the lyrics constrain it, giving the probability of each symbol per frame (CTC forward-backward).

ZIPA was never trained on Cantonese or singing in particular and, on its own, hears a sound as a similar one. The phone aligns with dictionary pronunciations,
so the student has to learn "give a high score when this dictionary symbol is being sung", not ZIPA's accent.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .const import TOP


@nb.njit(cache=True)
def _passes(em: np.ndarray, hop: np.ndarray) -> tuple[np.ndarray, float]:
    """em: T x S log probabilities; odd states are symbols, even states are blanks. hop[s]: may s be reached directly from s-2. Returns the probability of being in each state at each frame."""
    T, S = em.shape
    f, b = np.full((T, S), -np.inf), np.full((T, S), -np.inf)
    f[0, 0], f[0, 1] = em[0, 0], em[0, 1]
    for t in range(1, T):
        for s in range(S):
            x = f[t - 1, s]
            if s >= 1:
                x = np.logaddexp(x, f[t - 1, s - 1])
            if s >= 2 and hop[s]:
                x = np.logaddexp(x, f[t - 1, s - 2])
            f[t, s] = x + em[t, s]
    b[T - 1, S - 1] = b[T - 1, S - 2] = 0.0
    for t in range(T - 2, -1, -1):
        for s in range(S):
            x = b[t + 1, s] + em[t + 1, s]
            if s + 1 < S:
                x = np.logaddexp(x, b[t + 1, s + 1] + em[t + 1, s + 1])
            if s + 2 < S and hop[s + 2]:
                x = np.logaddexp(x, b[t + 1, s + 2] + em[t + 1, s + 2])
            b[t, s] = x
    total = np.logaddexp(f[T - 1, S - 1], f[T - 1, S - 2])
    g = f + b - total
    return np.exp(g), total


def guided(lp: np.ndarray, flat: list[int]) -> tuple[np.ndarray, np.ndarray, float] | None:
    """lp: T x V log probabilities, flat: the symbols sung, in order.

    Returns (probability of every symbol per frame T x V, the frame where each symbol appears, how much worse per symbol this is than what ZIPA heard by itself). None when it does not fit.
    """
    n = len(flat)
    if n == 0 or len(lp) < n + sum(a == b for a, b in zip(flat, flat[1:])) + 2:
        return None
    sym = np.zeros(2 * n + 1, np.int64); sym[1::2] = flat
    em = lp[:, sym].astype(np.float64)
    hop = np.zeros(len(sym), np.bool_)
    for s in range(3, len(sym), 2):
        hop[s] = sym[s] != sym[s - 2]
    g, total = _passes(em, hop)
    if not np.isfinite(total):
        return None
    q = np.zeros((len(lp), lp.shape[1]), np.float32)
    np.add.at(q.T, sym, g.T.astype(np.float32))
    at = g[:, 1::2].argmax(0)
    return q, np.maximum.accumulate(at), float((lp.max(1).sum() - total) / n)


def top_rows(q: np.ndarray) -> np.ndarray:
    """Turn probabilities into the on-disk format: ids and probabilities of the top few, one byte each."""
    top = np.argpartition(-q, TOP, 1)[:, :TOP]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(q, top, 1), 1), 1)
    p = np.take_along_axis(q, top, 1)
    return np.concatenate([top.astype(np.uint8), np.round(p * 255).clip(0, 255).astype(np.uint8)], 1)


def rooms(ends: list[tuple[int, int] | None], size: int, more: int = 5) -> list[tuple[int, int] | None]:
    """Extend every line by `more` frames on both sides; where neighbouring lines are close, stop halfway between them so that a later line does not overwrite an earlier one."""
    out: list[tuple[int, int] | None] = []
    for k, x in enumerate(ends):
        if x is None:
            out.append(None); continue
        a, b = x
        left = max((y[1] for y in ends[:k] if y), default=-10 ** 9); right = min((y[0] for y in ends[k + 1:] if y), default=10 ** 9)
        out.append((max(0, min(a, max(a - more, (left + a + 1) // 2))), min(size, max(b, min(b + more, (b + right + 1) // 2)))))
    return out
