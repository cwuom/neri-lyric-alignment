"""Check the manual labels of the singing data against ZIPA: ZIPA aligns the same phones again, and segments whose unit start times differ too much do not use their labels.

  python scripts/data/clean_labels.py gts          # write gts_ok.npy in NLA_PACK and print the state of every language and song
"""
from __future__ import annotations

import collections
import json
import sys

import numpy as np

from nla.align import ctc_align, line_conf
from nla.const import FPS, PACK, TOP, VOICED
from nla.phones import PHONES
from nla.synth import Teacher, held
from nla.zipa import SIZE, SUB, vocab

R = PACK
NEAR, KEEP = .25, .7          # at least seventy percent of the units must lie within 0.25 seconds of ZIPA

for src in sys.argv[1:]:
    es = json.loads((R / f"{src}.json").read_text(encoding="utf-8"))
    t = Teacher(R, src, f"{src}.i16")
    V = vocab()
    ph = [[V[c] for p in x for c in SUB.get(p, p) if c in V] for x in PHONES]
    near, conf, med = np.zeros(len(es)), np.zeros(len(es)), np.zeros(len(es))
    for i, e in enumerate(es):
        r = t.rows(int(e["off"]))
        p = np.full((len(r), SIZE), 1e-3, np.float32)
        for k in range(TOP - 1, -1, -1):
            p[np.arange(len(r)), r[:, k]] = np.maximum(r[:, TOP + k] / 255, 1e-3)
        lp = np.log(p)
        units = [[[q for x in e["ph"][w[1]:w[2]] if 0 < x[0] < VOICED for q in ph[int(x[0])]] for w in e["words"]]]
        if not units[0] or len(lp) < 2 * sum(map(len, units[0])) + 4:
            continue                                        # the audio is too short for this many phones, so the label must be wrong
        sp = ctc_align(lp, units, star_cost=1.0)
        d = np.array([abs(s[0] / FPS - w[0]) for s, w in zip(sp[0], e["words"]) if s])
        if len(d):
            near[i], med[i], conf[i] = (d < NEAR).mean(), np.median(d), line_conf(lp, units, sp)[0]
    ok = near >= KEEP
    np.save(R / f"{src}_ok.npy", ok)
    h = np.array([e["n"] for e in es]) / 57.6e6
    lang = np.array([e["lang"] for e in es]); val = np.array([held(e) for e in es])
    for l in dict.fromkeys(lang):
        m = lang == l
        print(f"{l}: {m.sum()} segments {h[m].sum():.1f} hours, usable labels {ok[m].mean():.1%} ({h[m & ok].sum():.1f} hours), usable in validation {ok[m & val].mean():.1%}; "
              f"distribution of the share of matching units " + " ".join(f"{a:.1f}from {np.mean((near[m] >= a) & (near[m] < a + .2)):.0%}" for a in (0, .2, .4, .6, .8)) + f" all match {np.mean(near[m] == 1):.0%}")
        by = collections.defaultdict(list)
        for i in np.flatnonzero(m):
            by[es[i]["song"], es[i]["singer"]].append(ok[i])
        worst = sorted(by.items(), key=lambda x: np.mean(x[1]))
        print("   worst songs", "; ".join(f"{a}/{b} {np.mean(v):.0%} ({len(v)} segments)" for (a, b), v in worst[:6]), "| best", "; ".join(f"{a} {np.mean(v):.0%}" for (a, _), v in worst[-3:]), flush=True)
