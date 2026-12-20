"""Make a recording sound like rap: shorten held notes and speed up the delivery without changing pitch. NumPy only, generated offline."""
from __future__ import annotations

import numpy as np

SR = 16000
FADE, SEEK = 128, 160                          # joins overlap by 8 ms; look 10 ms to either side for the best-matching waveform position


def splice(x: np.ndarray, parts: list[tuple[int, int]]) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Join the given segments of x (sample positions, end exclusive). Returns the audio and, per segment, (actual start, actual end, start in the output)."""
    out = np.zeros(sum(b - a for a, b in parts) + len(parts) * (SEEK + FADE) + FADE, np.float32)
    n, used = 0, []
    up = np.linspace(0, 1, FADE, dtype=np.float32)
    for a, b in parts:
        if n < FADE or b - a < 2 * FADE:
            out[n:n + b - a] = x[a:b]; used.append((a, b, n)); n += b - a
            continue
        tail = out[n - FADE:n]
        lo, hi = max(0, a - FADE - SEEK), min(len(x), a + SEEK)
        w = x[lo:hi]
        c = np.correlate(w, tail, "valid")
        e = np.sqrt(np.convolve(w * w, np.ones(FADE, np.float32), "valid") + 1e-8)
        s = lo + int(np.argmax(c / e))                    # the 8 ms from s overlap with the end of the previous segment
        out[n - FADE:n] = tail * (1 - up) + x[s:s + FADE] * up
        s += FADE
        out[n:n + b - s] = x[s:b]; used.append((s, b, n)); n += b - s
    return out[:n], used


def tempo(x: np.ndarray, rate: float, hop: int = 400) -> np.ndarray:
    """Time stretch without pitch change: take one short piece at a time, skip the surplus, join again."""
    if abs(rate - 1) < .02:
        return x
    k = int((len(x) - hop) / (hop * rate))
    return splice(x, [(int(i * hop * rate), int(i * hop * rate) + hop) for i in range(max(1, k))])[0]


def rap(x: np.ndarray, ph: np.ndarray, words: np.ndarray, vowels: set[int], r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Cut the held parts out using the phone labels. Returns (audio, new start second of every unit). ph is [phone, start, end]."""
    long_v, long_c, quiet = r.uniform(.055, .12), r.uniform(.05, .09), r.uniform(.03, .12)
    parts: list[list[int]] = []
    for p, s, e in ph:
        s, e = int(s * SR), min(len(x), int(e * SR))
        top = int(SR * (quiet if p == 0 else long_v if int(p) in vowels else long_c))
        if e - s > top + FADE * 2:                        # keep more of the beginning, the onset matters most
            head = int(top * .65)
            parts += [[s, s + head], [e - (top - head), e]]
        elif e > s:
            parts.append([s, e])
    merged: list[list[int]] = []
    for a, b in parts:
        if merged and a - merged[-1][1] <= 1:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    y, used = splice(x, [(a, b) for a, b in merged if b > a])
    out = []
    for t in words:
        q = int(t * SR)
        a, b, n = next((u for u in used if q < u[1]), used[-1])
        out.append((n + min(max(q - a, 0), b - a)) / SR)
    return y, np.array(out)
