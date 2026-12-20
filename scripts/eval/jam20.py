"""The 20 English songs of JamendoLyrics, measured as in the papers: word onsets, averaged within a song and then over songs, without line times (E63).

  python scripts/eval/jam20.py exams/t8/jam [exams/t13/jam]      # with two folders, also both models checking each other
"""
import json
import pathlib
import sys

import numpy as np

from nla import app
from nla.align import ctc_align
from nla.const import FPS

folders = [pathlib.Path(x) for x in sys.argv[1:]]
index = json.loads((folders[0] / "index.json").read_text(encoding="utf-8"))
results: dict[str, list[tuple]] = {}


def heard(d: pathlib.Path, k: int) -> tuple[np.ndarray, np.ndarray | None]:
    z = np.load(d / f"{k:03d}.npz")
    return z["lp"].astype(np.float32), z["v"] if "v" in z.files else None


def add(way: str, group: str, at: np.ndarray, ref: np.ndarray) -> None:
    """Words that were skipped are nan: left out of the mean error and counted as wrong."""
    e = np.abs(at - ref); on = ~np.isnan(e)
    results.setdefault(way, []).append((group, e[on].mean(), np.median(e[on]), (e[on] <= .3).sum() / len(e), (~on).mean()))


for k, r in enumerate(index):
    units, ref, first = r["units"], np.concatenate(r["ref"]), heard(folders[0], k)
    add("every word is placed, Python aligner", r["group"], np.array([x[0] / FPS if x else np.nan for l in ctc_align(first[0], units, star_cost=1.0) for x in l]), ref)
    for way, second in (("the app, one model", None), ("the app, two models", heard(folders[1], k) if len(folders) > 1 else None)):
        if second is None and way.endswith("two models"):
            continue
        start, *_ = app.align(units, first, second)
        add(way, r["group"], np.concatenate([np.full(len(x), np.nan) if x[0] <= 0 and x[-1] <= 0 else x for x in start]), ref)
for way, rows in results.items():
    print(way)
    for name, q in (("the 14 test songs", [x for x in rows if x[0] == "en_test"]), ("all 20 songs", rows)):
        m = np.array([x[1:] for x in q], float).mean(0)
        print(f"  {name}: mean {m[0]:.3f} s, median {m[1]:.3f} s, within 0.3 s {m[2]:.1%}, words skipped {m[3]:.1%}")
