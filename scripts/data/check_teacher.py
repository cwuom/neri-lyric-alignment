"""Check the teacher output before training: are the times right once placed in a window, are the real-song samples in step."""
from __future__ import annotations

import sys

import numpy as np

from nla.const import FPS, FRAMES, PACK, TOP, WIN
from nla.phones import ID
from nla.synth import Sampler, build_index, place
from nla.teacher import posterior, session
from nla.zipa import vocab

R, ok = PACK, True

# artificial data: one frame with a phone at 1.00 and at 3.00 seconds, blank elsewhere; see which frame it lands on for various speeds and offsets
rows = np.zeros((300, 2 * TOP), np.uint8); rows[:, TOP] = 255
for k, p in ((50, 7), (150, 9)):
    rows[k, 0], rows[k, TOP] = p, 200
bad = 0
for t in (-.73, 0, .31, 2.07):
    for sp in (.84, .93, 1.0, 1.07, 1.19):
        out = np.zeros((FRAMES, 2 * TOP), np.uint8); place(out, rows, t, sp)
        for k, p in ((50, 7), (150, 9)):
            want = (t + k / FPS / sp) * FPS
            got = np.flatnonzero(out[:, 0] == p)
            if want > 2 and (len(got) == 0 or abs(got.mean() - want) > 1.2):
                bad += 1; print("misplaced", t, sp, p, want, got)
print("placement check", "passed" if not bad else f"{bad} errors"); ok &= not bad

build_index(R)
V = vocab()
same = {ID[p]: V[p] for p in "a i u e o m n s ŋ f l".split()}              # phones written the same way on both sides
s = Sampler(R, "train", 11)
for name, fix in (("original speed", 1.0), ("faster", 1.17), ("slower", .86)):
    s.speed = lambda: fix                                                   # noqa: B023 used up within the same iteration
    d = []
    for _ in range(150):
        _, _, lab, _, tea = s.sample()
        for a, b in same.items():
            on = np.flatnonzero((lab == a) & (np.r_[0, lab[:-1]] != a))
            for f in np.flatnonzero((tea[:, 0] == b) & (np.r_[0, tea[:-1, 0]] != b)):
                if len(on) and abs(on - f).min() < 12:
                    d.append((f - on[np.argmin(abs(on - f))]) * 1000 / FPS)
    q = np.percentile(d, [25, 50, 75])
    print(f"{name}: teacher phones against manual labels, median {q[1]:.0f} ms, quartiles {q[0]:.0f} to {q[2]:.0f} ({len(d)})"); ok &= abs(q[1]) <= 40 and len(d) > 500

# Give the sampler's vocals (with speed changes) back to ZIPA and compare the time of the same phone with the teacher output that came with the sample.
# Measuring by matching loudness with phone density does not work: phones cluster at the start of a unit while loudness drags on, so even the reliably labelled GTSinger would show 140 to 180 ms.
S = session(6)
starts = lambda x: np.flatnonzero((x > 2) & (x != np.r_[0, x[:-1]]))
for real in (1.0, 0.0):
    for name, fix in (("original speed", 1.0), ("faster", 1.17), ("slower", .86)):
        s = Sampler(R, "train", 21, real)
        s.speed = lambda: fix                                               # noqa: B023
        d, tot = [], 0
        for _ in range(25):
            v, i, lab, _, tea = s.sample()
            assert np.isfinite(v).all() and len(v) == WIN and (not real or (lab == 255).all())
            t = tea[:, 0].astype(int)
            if (t > 2).mean() < .05:
                continue
            y = posterior(S, v)[0].argmax(1); q = starts(t)
            for f in starts(y):
                c = q[t[q] == y[f]]; tot += 1
                if len(c) and abs(c - f).min() <= 15:
                    d.append((c[np.argmin(abs(c - f))] - f) * 1000 / FPS)
        q = np.percentile(d, [10, 50, 90])
        print(f"{'real songs' if real else 'singing data'} {name}: attached teacher minus fresh listening, median {q[1]:+.0f} ms, 10th to 90th percentile {q[0]:+.0f} to {q[2]:+.0f}, matched {len(d) / tot:.0%} ({tot})", flush=True)
        ok &= abs(q[1]) <= 20 and q[0] >= -60 and q[2] <= 60 and len(d) > .6 * tot
print("passed" if ok else "failed")
sys.exit(not ok)
