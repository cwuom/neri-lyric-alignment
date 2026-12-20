"""CTC forced alignment of a whole song. Wildcards between lines absorb vocals that are not in the lyrics (backing vocals, ad-libs, repeated sections)."""
from __future__ import annotations

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _viterbi(em, skip_ok, start_ok, enter, gain, jump, jcost):
    """em: T x S log probabilities. State s can stay, come from s-1, and from s-2 when skip_ok[s].

    enter[s]: add gain[t] on the frame that enters s. When jump[s] >= 0, s can also be reached from jump[s] (skipping a whole line) at cost jcost[s]. Returns the state of every frame.
    """
    T, S = em.shape
    prev = np.full(S, -np.inf, np.float32)
    for s in range(S):
        if start_ok[s]:
            prev[s] = em[0, s]
    bp = np.zeros((T, S), np.uint8)
    cur = np.empty(S, np.float32)
    for t in range(1, T):
        for s in range(S):
            b, k = prev[s], 0
            g = gain[t] if enter[s] else 0.0
            if s >= 1 and prev[s - 1] + g > b:
                b, k = prev[s - 1] + g, 1
            if s >= 2 and skip_ok[s] and prev[s - 2] + g > b:
                b, k = prev[s - 2] + g, 2
            if jump[s] >= 0 and prev[jump[s]] - jcost[s] > b:
                b, k = prev[jump[s]] - jcost[s], 3
            cur[s] = b + em[t, s]
            bp[t, s] = k
        prev, cur = cur, prev
    s = S - 1
    if prev[S - 2] > prev[s]:
        s = S - 2
    path = np.empty(T, np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = s
        k = bp[t, s]
        s = jump[s] if k == 3 else s - k
    return path


def _run(cols, skip, owner, lines, gaps, line_skip, enter=None, gain=None):
    """gaps[i] and gaps[i + 1] are the between-line states before and after line i. line_skip: cost per phone of skipping a line, None means skipping is not allowed."""
    em = np.stack(cols, 1).astype(np.float32)
    T, S = em.shape
    start_ok = np.zeros(S, np.bool_); start_ok[:2 if enter is not None else 3] = True
    jump, jcost = np.full(S, -1, np.int32), np.zeros(S, np.float32)
    if line_skip is not None:
        for i, line in enumerate(lines):
            if gaps[i + 1] != gaps[i]:
                jump[gaps[i + 1]] = gaps[i]; jcost[gaps[i + 1]] = line_skip * sum(map(len, line))
    path = _viterbi(em, np.array(skip), start_ok, np.zeros(S, np.bool_) if enter is None else np.array(enter),
                    np.zeros(T, np.float32) if gain is None else gain.astype(np.float32), jump, jcost)
    out: list[list[tuple[int, int] | None]] = [[None] * len(l) for l in lines]
    for t, s in enumerate(path):
        o = owner[s]
        if o:
            a = out[o[0]][o[1]]
            out[o[0]][o[1]] = (a[0] if a else t, t)
    return out


def second_pass(spans, lines, T: int, again) -> list[bool]:
    """Align each skipped line by itself in the gap between its neighbours. again(f0, f1, lines) returns results relative to f0. Edits spans in place and returns, per line, whether it was skipped."""
    missed = [any(u for u in l) and not any(s) for l, s in zip(lines, spans)]
    i = 0
    while i < len(lines):
        if not missed[i]:
            i += 1; continue
        j = i
        while j < len(lines) and (missed[j] or not any(lines[j])):
            j += 1
        f0 = max((s[1] + 1 for l in spans[:i] for s in l if s), default=0)
        f1 = min((s[0] for l in spans[j:] for s in l if s), default=T)
        if f1 - f0 > 2 * sum(len(u) for l in lines[i:j] for u in l) + 3:
            for k, r in enumerate(again(f0, f1, lines[i:j])):
                spans[i + k] = [s and (s[0] + f0, s[1] + f0) for s in r]
        i = j
    return missed


def ctc_align(logp: np.ndarray, lines: list[list[list[int]]], blank: int = 0, star_cost: float = 1.0,
              line_skip: float | None = None) -> list[list[tuple[int, int] | None]]:
    """logp: T x V. lines: line -> unit -> phone ids. Returns (first frame, last frame) of every unit; None for a unit without phones.

    star_cost: how far the wildcard lies below the most likely symbol of the frame. At 0 the wildcard steals the lyrics; too large and backing-vocal passages drag the lyrics along.
    """
    star = logp.max(1) - star_cost
    cols, skip, owner, last, gaps = [], [], [], None, [0]
    def add(col, sk, own):
        cols.append(col); skip.append(sk); owner.append(own)
    add(star, False, None)
    for li, line in enumerate(lines):
        for ui, unit in enumerate(line):
            for p in unit:
                # a blank may be skipped unless the same phone stands on both sides
                add(logp[:, blank], False, None)
                add(logp[:, p], last is None or last != p, (li, ui))
                last = p
        add(logp[:, blank], False, None)
        add(star, True, None)
        gaps.append(len(cols) - 1)
        last = None
    out = _run(cols, skip, owner, lines, gaps, line_skip)
    if line_skip is not None:
        second_pass(out, lines, len(logp), lambda a, b, l: ctc_align(logp[a:b], l, blank, star_cost))
    return out


def fill(spans: list[list[tuple[int, int] | None]]) -> list[list[float]]:
    """Units without phones (punctuation, unreadable characters) are placed between their neighbours. Returns the start frame of every unit."""
    flat = [x[0] if x else np.nan for l in spans for x in l]
    v = np.array(flat, float)
    i = np.arange(len(v)); ok = ~np.isnan(v)
    v = np.interp(i, i[ok], v[ok])
    out, k = [], 0
    for l in spans:
        out.append([float(q) for q in v[k:k + len(l)]]); k += len(l)
    return out


def hmm_align(logp: np.ndarray, lines: list[list[list[int]]], onset: np.ndarray | None = None, sil: int = 0,
              star_cost: float = 2.0, onset_w: float = 0.5, sil_bias: float = 0.0, line_skip: float | None = None) -> list[list[tuple[int, int] | None]]:
    """Alignment for the frame-wise phone head: every phone takes at least one frame, there may be silence between units, and silence or vocals outside the lyrics between lines.

    logp: T x V with the prior already subtracted. onset: T, the log probability of "a unit starts here", added on the first frame of every unit.
    """
    filler = np.maximum(logp[:, sil] + sil_bias, np.delete(logp, sil, 1).max(1) - star_cost)
    quiet = logp[:, sil] + sil_bias
    cols, skip, owner, enter, gaps = [filler], [False], [None], [False], [0]
    for li, line in enumerate(lines):
        for ui, unit in enumerate(line):
            for k, p in enumerate(unit):
                cols.append(logp[:, p]); owner.append((li, ui))
                skip.append(k == 0 and len(cols) > 2)      # the first phone of a unit may skip the silence state before it
                enter.append(k == 0)
            if unit:
                cols.append(quiet); skip.append(False); owner.append(None); enter.append(False)
        if owner[-1] is None:
            cols[-1] = filler
        gaps.append(len(cols) - 1)
    out = _run(cols, skip, owner, lines, gaps, line_skip, enter, None if onset is None else onset_w * onset)
    if line_skip is not None:
        second_pass(out, lines, len(logp), lambda a, b, l: hmm_align(logp[a:b], l, None if onset is None else onset[a:b], sil, star_cost, onset_w, sil_bias))
    return out


def line_conf(logp: np.ndarray, lines: list[list[list[int]]], spans: list[list[tuple[int, int] | None]]) -> list[float]:
    """Confidence of every line, 0 to 1: the highest probability each phone of the line reaches within its aligned range, as a geometric mean. Lines without phones get 0."""
    out = []
    for line, sp in zip(lines, spans):
        v = [max(float(logp[s[0]:s[1] + 1, p].max()), -7.0) for u, s in zip(line, sp) if s for p in u]
        out.append(float(np.exp(np.mean(v))) if v else 0.0)
    return out


def trusted(conf: list[float], hi: float = .1, lo: float = .03, run: int = 3) -> list[bool]:
    """Which lines may be shown word by word. Lines reaching hi are trusted outright; a run of at most `run` weaker lines is trusted as well when none falls below lo and both neighbours are trusted."""
    k = [c >= hi for c in conf]
    out, i = k[:], 0
    while i < len(k):
        j = i
        while j < len(k) and not k[j]:
            j += 1
        if 0 < j - i <= run and i > 0 and j < len(k) and min(conf[i:j]) >= lo:
            out[i:j] = [True] * (j - i)
        i = max(j, i + 1)
    return out
