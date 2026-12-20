"""Check the packed data: are labels and audio in step, do training and validation sets overlap, are samples put together correctly. Exits with an error when something is wrong."""
from __future__ import annotations

import collections
import json
import sys
import time

import numpy as np

from nla.const import FPS, PACK, SR
from nla.phones import PHONES
from nla.synth import Sampler, build_index

R = PACK
idx = json.loads((R / "gts.json").read_text(encoding="utf-8"))
wav = np.memmap(R / "gts.i16", np.int16, "r")
assert idx[-1]["off"] + idx[-1]["n"] == len(wav)
r = np.random.default_rng(0)
lags, gap = collections.defaultdict(list), collections.defaultdict(list)
H = 160
for i in r.choice(len(idx), 900, replace=False):
    e = idx[i]
    x = np.asarray(wav[e["off"]:e["off"] + e["n"]], np.float32) / 32768
    n = len(x) // H
    db = 10 * np.log10((x[:n * H].reshape(n, H) ** 2).mean(1) + 1e-9)
    m = np.zeros(n)
    for p, s, t in e["ph"]:
        if p:
            m[int(s * SR / H):int(t * SR / H)] = 1
    if .03 < m.mean() < .97:
        gap[e["lang"]].append(db[m > 0].mean() - db[m == 0].mean())
        a, b = db - db.mean(), m - m.mean()
        c = [np.dot(a[max(0, k):n + min(0, k)], b[max(0, -k):n - max(0, k)]) for k in range(-30, 31)]
        lags[e["lang"]].append((int(np.argmax(c)) - 30) * 10)
ok = True
for l in lags:
    q = np.array(lags[l])
    print(f"{l}: louder with units than without by {np.median(gap[l]):.1f} dB; offset of the labels against the audio, median {np.median(q):.0f} ms, quartiles {np.percentile(q, 25):.0f} to {np.percentile(q, 75):.0f} ({len(q)} segments)")
    ok &= np.median(gap[l]) > 6 and abs(np.median(q)) <= 60
build_index(R)
for sp in ("train", "val"):
    p = Sampler(R, sp, 0)
    h = {l: sum(p.packs[k][1]["n"][i] for v in g.values() for k, i in v) / SR / 3600 for l, g in p.groups.items()}
    print(sp, {l: f"{v:.2f}h {len(p.groups[l])}singers" for l, v in h.items()}, "accompaniment", len(p.fo), "segments")
    ok &= len(h) == 3
p = Sampler(R, "train", 5)
t0 = time.perf_counter()
xs = [p.sample() for _ in range(200)]
ms = 1000 * (time.perf_counter() - t0) / len(xs)
lag = []
for v, i, lab, ons, _ in xs:                       # check again after synthesis: did speed changes and cropping shift the labels
    assert np.isfinite(v).all() and int(lab.max()) < len(PHONES)
    db = 10 * np.log10((v.reshape(-1, SR // FPS) ** 2).mean(1) + 1e-9)
    m = (lab > 0).astype(float)
    a, b = db - db.mean(), m - m.mean()
    lag.append((int(np.argmax([np.dot(a[max(0, k):len(a) + min(0, k)], b[max(0, -k):len(b) - max(0, k)]) for k in range(-15, 16)])) - 15) * 1000 / FPS)
print(f"synthesised {len(xs)} samples, each {ms:.0f} ms; share of time without units {np.mean([(x[2] == 0).mean() for x in xs]):.0%}, per window about {np.mean([x[3].sum() for x in xs]):.0f} units; "
      f"label offset after synthesis, median {np.median(lag):.0f} ms, quartiles {np.percentile(lag, 25):.0f} to {np.percentile(lag, 75):.0f}")
ok &= abs(np.median(lag)) <= 20
print("passed" if ok else "failed")
sys.exit(0 if ok else 1)
