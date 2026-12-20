"""Draw a batch of samples before training: how often each source is drawn, the share of the three kinds of labels, any damaged data.

  python scripts/data/check_sampler.py <data folder> [number of samples]
"""
import collections
import pathlib
import sys
import time

import numpy as np

from nla.const import TOP, UNSURE, VOICED
from nla.synth import LYRIC_P, Sampler, build_index

root, n = pathlib.Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 400
build_index(root)
for split in ("train", "val"):
    s = Sampler(root, split, 1, .65); names = [x for x in LYRIC_P if (root / f"{x}_t.npz").exists()]
    print(split, "a cappella", {l: f"{len(g)} singers {sum(map(len, g.values()))} segments" for l, g in s.groups.items()}, "| whole songs", {pathlib.Path(f.name).name: len(z["use"]) for _, f, _, _, z in s.lyric})
    t0, c, voiced = time.perf_counter(), collections.Counter(), 0
    for k in range(n):
        v, i, lab, ons, tea = s.sample()
        assert v.shape == i.shape and np.isfinite(v).all() and lab.shape == ons.shape == (len(tea),) and np.abs(v).max() < 4, "wrong shape or values"
        assert np.abs(i).max() > 0 and tea[:, TOP:].sum() > 0, "accompaniment or teacher is empty"
        for q in np.unique(lab):
            c["singing" if q == VOICED else "unknown" if q == UNSURE else "silent" if q == 0 else "by phone"] += (lab == q).sum()
        voiced += (lab == VOICED).any()
    print(split, f"{(time.perf_counter() - t0) / n * 1000:.0f} ms each, samples with 'someone sings' marks {voiced / n:.0%}, frames", {k: f"{v / sum(c.values()):.0%}" for k, v in c.items()}, flush=True)
