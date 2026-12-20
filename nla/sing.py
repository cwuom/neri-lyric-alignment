"""Make speech resemble singing: hold every syllable to a beat, replace the pitch with a melody, keep the voice. Generated offline with WORLD analysis and synthesis.

There is no openly downloadable Cantonese singing, only speech. Only the rhyme is held; the initial keeps its original speed, as it does when people sing.
Returns, for every output time, the matching moment in the original recording, so the teacher output and the unit times move along and nothing has to be heard again.
"""
from __future__ import annotations

import numpy as np

SR, STEP = 16000, .005                                   # one WORLD frame every 5 ms
BEATS = (.5, .5, .5, 1, 1, 1, 1.5, 2)                    # how many beats a syllable is held
SCALE = np.array([0, 2, 4, 7, 9])                        # pentatonic scale, a random walk on it rarely sounds bad


def melody(n: int, r: np.random.Generator) -> np.ndarray:
    """Pitches of n syllables in semitones, averaging about 0. Neighbouring syllables mostly differ by one or two steps."""
    steps = np.cumsum(r.choice([-3, -2, -1, -1, 0, 0, 1, 1, 2, 3], n))
    steps = steps - np.round(steps.mean()).astype(int)
    steps = np.clip(steps, -5, 5)
    return 12.0 * np.floor_divide(steps, 5) + SCALE[np.mod(steps, 5)] - 4


def plan(start: np.ndarray, vowel: np.ndarray, end: np.ndarray, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Original (start, moment the rhyme settles, end) of every syllable -> control points (output time, original time). Pauses between syllables stay as they were."""
    beat = 60 / r.uniform(66, 150)
    out, src, t = [0.0], [0.0], 0.0
    last = len(start) - 1
    for i, (a, v, b) in enumerate(zip(start, vowel, end)):
        t += max(0.0, a - src[-1]); out.append(t); src.append(a)                       # pause
        t += v - a; out.append(t); src.append(v)                                       # initial
        natural = b - v
        hold = beat * r.choice(BEATS) * (1.6 if i == last or (i < last and start[i + 1] - b > .15) else 1) - (v - a)
        t += np.clip(hold, .7 * natural, 2.6); out.append(t); src.append(b)            # rhyme
    return np.array(out), np.array(src)


def contour(notes: np.ndarray, begin: np.ndarray, finish: np.ndarray, n: int, r: np.random.Generator) -> np.ndarray:
    """Pitch of every frame in semitones: glide between syllables, vibrato on held notes, plus a little instability."""
    t = np.arange(n) * STEP
    mid = np.searchsorted(begin, t, "right") - 1
    c = notes[np.clip(mid, 0, len(notes) - 1)].astype(float)
    k = np.hanning(int(r.uniform(.04, .11) / STEP) | 1); k /= k.sum()
    c = np.convolve(np.pad(c, len(k) // 2, "edge"), k, "valid")
    rate, depth = r.uniform(4.8, 6.6), r.uniform(.15, .8)
    for a, b in zip(begin, finish):
        if b - a > .45:
            u = np.clip((t - a - .25) / .25, 0, 1) * (t < b)
            c += u * depth * np.sin(2 * np.pi * rate * (t - a))
    slow = np.interp(t, np.arange(0, t[-1] + .4, .2), r.normal(0, .18, len(np.arange(0, t[-1] + .4, .2))))
    return c + slow


def bridge(f0: np.ndarray, vowel: np.ndarray, end: np.ndarray) -> np.ndarray:
    """When most frames of a rhyme are voiced, fill the few unvoiced ones in the middle. Creaky and laryngealised voice breaks up, and once held it would turn into a hiss."""
    f0 = f0.copy()
    for a, b in zip(vowel, end):
        i, j = int(a / STEP), min(len(f0), int(b / STEP))
        on = np.flatnonzero(f0[i:j] > 0)
        if len(on) > .4 * (j - i) and len(on) > 1:
            k = np.arange(on[0], on[-1] + 1)
            f0[i + k] = np.interp(k, on, f0[i:j][on])
    return f0


def sing(x: np.ndarray, start: np.ndarray, vowel: np.ndarray, end: np.ndarray, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x: speech at 16 kHz. The three arrays give start, rhyme settled and end of every syllable in seconds. Returns (singing, output times of the control points, original times of the control points)."""
    import pyworld as pw

    x = x.astype(np.float64)
    f0, t = pw.dio(x, SR, f0_floor=65, f0_ceil=520, frame_period=STEP * 1000)
    if not (f0 > 0).any():
        raise ValueError("no pitch")
    m = np.median(f0[f0 > 0])                                                           # measure again with a range narrowed to this speaker, to avoid octave jumps
    f0, t = pw.dio(x, SR, f0_floor=max(60.0, .6 * m), f0_ceil=min(600.0, 1.8 * m), frame_period=STEP * 1000)
    f0 = pw.stonemask(x, f0, t, SR)
    f0 = bridge(f0, vowel, end)
    sp, ap = pw.cheaptrick(x, f0, t, SR), pw.d4c(x, f0, t, SR)
    out, src = plan(start, vowel, end, r)
    total = out[-1] + max(0.0, len(x) / SR - src[-1])
    out, src = np.r_[out, total], np.r_[src, len(x) / SR]
    n = int(total / STEP)
    at = np.interp(np.arange(n) * STEP, out, src) / STEP
    lo = np.clip(at.astype(int), 0, len(f0) - 1); hi = np.minimum(lo + 1, len(f0) - 1); w = (at - lo)[:, None]
    log = np.log(sp + 1e-12)
    env = log[lo] * (1 - w) + log[hi] * w
    ape = ap[lo] * (1 - w) + ap[hi] * w
    voiced = f0[np.where(at - lo < .5, lo, hi)] > 0
    begin, finish = np.interp(vowel, src, out), np.interp(end, src, out)
    if (f := r.uniform(.9, 1.14)) and abs(f - 1) > .02:                                # a different person: scale the whole spectral envelope
        q = np.clip(np.arange(env.shape[1]) / f, 0, env.shape[1] - 1); a = q.astype(int); b = np.minimum(a + 1, env.shape[1] - 1); u = q - a
        env = env[:, a] * (1 - u) + env[:, b] * u
    level = env.mean(1)                                                                # when singing, loudness within a syllable is flatter than in speech
    for a, b in zip(begin, finish):
        i, j = int(a / STEP), min(n, int(b / STEP))
        if j - i > 8:
            top = np.quantile(level[i:j], .8)
            env[i:j] += (np.clip(top - level[i:j], 0, 4) * r.uniform(.3, .8) * voiced[i:j])[:, None]      # breath noise must not be raised along with it
    base = np.median(f0[f0 > 0]) * 2 ** (r.uniform(0, 9) / 12)                          # singing is usually higher than speech
    note = melody(len(start), r)
    pitch = np.clip(base * 2 ** (contour(note, begin, finish, n, r) / 12), 75, 900) * voiced
    y = pw.synthesize(pitch, np.exp(env).copy(order="C"), np.clip(ape, 0, 1).copy(order="C"), SR, STEP * 1000)
    y = y[:int(total * SR)].astype(np.float32)
    return y * min(1.0, .95 / (np.abs(y).max() + 1e-9)), out, src
