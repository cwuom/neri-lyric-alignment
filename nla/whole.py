"""Trains on the total score of a whole passage: the lyrics in their true position must beat every misplaced arrangement (E70).

The state chain is the one the app uses for placement: vocals outside the lyrics, blank, symbol, blank, symbol ..., with optional vocals outside the lyrics before and after each line.
The numerator only allows symbols near their true times, the denominator allows any placement. The loss is the difference of the two totals and the gradient the difference of the two occupancies, so places that would never be misplaced get no gradient.
"""
from __future__ import annotations

import numpy as np
import torch

from nla.misplace import FIRST, FOREIGN

try:
    from numba import njit, prange
except ImportError:
    prange = range

    def njit(*_, **__):
        return lambda f: f

REACH = 20                   # in the numerator a symbol may be this many frames off; the target hears isolated vocals and differs slightly from what is heard in the mix
FAR = 50                     # in the denominator, more than this many frames away counts as misplaced
BROKEN = 10                  # the same sound, unclear in the middle, with no definite blank and no longer gap than this, still counts as one
SPLIT, SHORT = 25, 12        # a pause of this many frames starts a new line; once a line has this many symbols, a pause slightly under half as long does too


@njit(cache=True)
def chain(best, sure, most):
    """Read from the target which symbols were sung. Returns which column each state uses (-1 is vocals outside the lyrics), whether the previous state may be skipped, the earliest and latest frame of each symbol, and the number of symbols."""
    T = len(best)
    col, skip = np.zeros(4 * most + 2, np.int64), np.zeros(4 * most + 2, np.bool_)
    lo, hi = np.full(4 * most + 2, -1, np.int64), np.full(4 * most + 2, -1, np.int64)
    col[0] = -1; S, count, line, last, previous = 1, 0, 0, -1, -1
    f, quiet = 0, False
    while f < T and count < most:
        if not sure[f] or best[f] < FIRST:
            quiet |= sure[f]
            f += 1
            continue
        g = f
        while g + 1 < T and sure[g + 1] and best[g + 1] == best[f]:
            g += 1
        gap = f - last - 1                                   # how many frames are empty in between
        if best[f] == previous and not quiet and gap < BROKEN:
            hi[S - 1] = last = g; f = g + 1
            continue
        quiet = False
        if count and (gap >= SPLIT or (line >= SHORT and gap >= SPLIT // 2)):
            col[S] = 0; col[S + 1] = -1; skip[S + 1] = True; S += 2; line, previous = 0, -1
        col[S] = 0; col[S + 1] = best[f]; skip[S + 1] = best[f] != previous; lo[S + 1], hi[S + 1] = f, g; S += 2
        previous = best[f]; last = g; count += 1; line += 1
        f = g + 1
    col[S] = 0; col[S + 1] = -1; skip[S + 1] = True; S += 2
    return col[:S], skip[:S], lo[:S], hi[:S], count


QUICK = {"reassoc", "contract", "arcp", "nsz"}            # not every fast-math option can be used: some assume there is no division by zero and no infinity, which would disable the checks


@njit(cache=True, fastmath=QUICK)
def usage(e, skip, frm, to):
    """e is the score (not a logarithm) of being in each state at each frame; at frame f only states frm[f] to to[f] may be occupied.

    Returns whether it could be computed, the log of the total score, and the probability of each state per frame. Scores need double precision: when the accompaniment covers the vocals,
    "the probability of "being halfway at symbol 100" can be as small as e to the minus several hundred, which becomes 0 in single precision.
    """
    T, S = e.shape
    a = np.zeros((T, S + 2))                 # two extra zero columns on the left, so the first two states need no special case
    total = 0.0
    for s in range(frm[0], min(to[0], 3)):
        a[0, s + 2] = e[0, s]
    for f in range(T):
        u, v = frm[f], to[f]
        if f:
            p, q, w = a[f - 1], a[f], e[f]
            for s in range(u, v):
                q[s + 2] = (p[s + 2] + p[s + 1] + skip[s] * p[s]) * w[s]
        if f == T - 1:
            u = max(u, S - 3)
        c = 0.0
        for s in range(u, v):
            c += a[f, s + 2]
        if not c > 0:
            return False, 0.0, a[:, 2:]
        total += np.log(c); c = 1 / c
        for s in range(frm[f], v):
            a[f, s + 2] *= c
    b, w = np.zeros(S + 2), np.zeros(S + 2)
    b[S - 3:S] = 1
    for f in range(T - 1, -1, -1):
        u, v = frm[f], to[f]; q, r = a[f], e[f]
        n = 0.0
        for s in range(u, v):
            x = q[s + 2] * b[s]; w[s] = b[s] * r[s]; q[s + 2] = x; n += x
        if not n > 0:
            return False, 0.0, a[:, 2:]
        n = 1 / n
        for s in range(u, v):
            q[s + 2] *= n
        if f:
            lo, hi = frm[f - 1], to[f - 1]; c = 0.0
            for s in range(lo, min(u, hi)):                  # states outside the window cannot be occupied in the next frame
                w[s] = 0
            for s in range(v, min(hi + 2, S)):
                w[s] = 0
            for s in range(lo, hi):
                x = w[s] + w[s + 1] + skip[s + 2] * w[s + 2]; b[s] = x; c += x
            if not c > 0:
                return False, 0.0, a[:, 2:]
            c = 1 / c
            for s in range(lo, hi):
                b[s] *= c
    return True, total, a[:, 2:]


@njit(parallel=True, cache=True)
def compare(lp, best, sure, most, boost):
    """Returns, per sample, (denominator - numerator), the number of symbols (negative when it could not be computed) and the gradient for every log probability."""
    B, T, K = lp.shape
    value, count, grad = np.zeros(B), np.zeros(B, np.int64), np.zeros((B, T, K), np.float32)
    for i in prange(B):
        col, skip, lo, hi, n = chain(best[i], sure[i], most)
        if n < 8:
            continue
        S = len(col)
        jump = np.zeros(S + 2, np.float32); jump[:S] = skip
        free, near = np.zeros((T, S), np.float32), np.zeros((T, S), np.float32)
        x = np.zeros(K + 1, np.float32); x[K] = np.exp(-FOREIGN)             # the last column is vocals outside the lyrics
        extra = np.float32(np.exp(boost)); where = np.where(col < 0, K, col)
        frm, to, all_, end = np.zeros(T, np.int64), np.full(T, S, np.int64), np.zeros(T, np.int64), np.full(T, S, np.int64)
        for f in range(T):
            top = lp[i, f].max()
            for k in range(K):
                x[k] = np.exp(lp[i, f, k] - top)
            # the window of the numerator: earlier symbols are finished and later ones have not started, so no other state can be occupied
            for s in range(S):
                v = x[where[s]]
                near[f, s] = v
                if lo[s] >= 0:
                    if f < lo[s] - REACH or f > hi[s] + REACH:
                        near[f, s] = 0
                        if f > hi[s] + REACH:
                            frm[f] = s + 1
                        elif to[f] == S:
                            to[f] = s
                    if f < lo[s] - FAR or f > hi[s] + FAR:
                        v *= extra
                free[f, s] = v
        fine, right, gr = usage(near, jump, frm, to)
        if fine:
            fine, whole, gw = usage(free, jump, all_, end)
        if not fine:
            count[i] = -n
            continue
        value[i], count[i] = whole - right, n
        for f in range(T):
            for s in range(S):
                if col[s] >= 0:
                    grad[i, f, col[s]] += gw[f, s] - gr[f, s]
    return value, count, grad


lost = [0, 0]                # samples that could not be computed, samples computed in total


def whole_loss(z: torch.Tensor, target: torch.Tensor, boost: float = 0.0, most: int = 260) -> torch.Tensor:
    """z is the student's output, target the log probabilities to aim for, both [B, T, symbols]. Returns the mean loss per symbol."""
    lp = z.float().log_softmax(-1)
    p, best = target.max(-1)
    value, count, grad = compare(lp.detach().cpu().numpy(), best.cpu().numpy(), (p > -.7).cpu().numpy(), most, boost)
    lost[0] += int((count < 0).sum()); lost[1] += len(count)
    n = max(int(count.clip(0).sum()), 1)
    over = lp - lp.amax(-1, keepdim=True)                                 # vocals outside the lyrics are priced by the highest score, so the highest score needs a gradient too
    back = (over * torch.from_numpy(grad).to(lp.device)).sum() / n        # the value has no meaning, only the gradient does
    return back - back.detach() + float(value.sum()) / n
