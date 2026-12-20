"""When does a unit stop being sung: compares several ways to set the end, starting from the start times given by the app's aligner.

  python scripts/eval/word_ends.py <output folder of exam_ends.py> [--all] [--hints: with line times]

The target is what word-by-word TTML lyrics need: every unit has a start and an end; the end is not later than the next unit of the same line; a held note stays lit until it is over;
a pause in the middle leaves a gap; a line ends when its last unit ends.
Only units whose start is within 0.3 seconds count: when the start is wrong, the end has no meaning.
The labels of GTSinger and M4Singer were checked phone by phone by people; the ends in Jamendo were set by ear.
"""
from __future__ import annotations

import collections
import ctypes
import json
import pathlib
import re
import shutil
import sys

import numpy as np

from nla import app

ROOT = pathlib.Path(__file__).resolve().parents[2]
FPS = 50


def without_allowance() -> ctypes.CDLL:
    """The aligner with the allowance in the end rule set to 0, so that the end it returns is the position of the last phone (or the start of the next unit)."""
    tmp = ROOT / "build/raw"; shutil.rmtree(tmp, ignore_errors=True)
    for d in ("lyricalign", "vocalsep"):
        shutil.copytree(app.NATIVE / d, tmp / d)
    f = tmp / "lyricalign/neri_lyricalign_song.cpp"
    text, hit = re.subn(r"(constexpr int kReleaseMs = )\d+;", r"\g<1>0;", f.read_text(encoding="utf-8"))
    assert hit == 1
    f.write_text(text, encoding="utf-8")
    return app.build(tmp)


def gather(post: pathlib.Path, hints: bool = False) -> list[dict]:
    """One record per unit: labelled start and end, aligned start and last phone, start of the next unit (at the end of a line, of the next line), and the frame values of this stretch."""
    raw, out = without_allowance(), []
    for k, r in enumerate(json.loads((post / "index.json").read_text(encoding="utf-8"))):
        z = np.load(post / f"{k:03d}.npz")
        lp, ph = z["lp"].astype(np.float32), z["ph"].astype(np.float32)
        keep = [[(u, s, e) for u, s, e in zip(*q) if u] for q in zip(r["units"], r["ref"], r["end"])]
        keep = [l for l in keep if l]
        units, starts = [[u for u, _, _ in l] for l in keep], [l[0][1] for l in keep] if hints else None
        a, b, _, tr, _ = app.align(units, (lp, None), starts=starts, lib=raw)
        new = np.concatenate(app.align(units, (lp, voiced(ph)), starts=starts)[1]); a, b = np.concatenate(a), np.concatenate(b)
        i, flat = 0, [x for l in keep for x in l]
        for li, l in enumerate(keep):
            for w in range(len(l)):
                last = w + 1 == len(l)
                nxt = a[i + 1] if i + 1 < len(flat) else len(lp) / FPS
                if nxt <= a[i]:                       # two lines sung at once: the later line starts earlier and cannot be used to cut this one off
                    nxt = len(lp) / FPS
                if abs(a[i] - flat[i][1]) <= .3 and tr[li]:
                    gap = flat[i + 1][1] - flat[i][2] if i + 1 < len(flat) else 9.
                    out.append({"g": r["group"], "lang": r["lang"], "song": k, "last": last, "s": flat[i][1], "e": flat[i][2], "gap": gap,
                                "a": a[i], "b": b[i], "n": nxt, "app": new[i], "ph": ph, "lp": lp})
                i += 1
    return out


def voiced(ph: np.ndarray) -> np.ndarray:
    """Log odds of "someone sings" versus "nobody sings" per frame. Column 0 is nobody singing, the last column is the unit onset."""
    q = ph[:, 0]
    return np.log1p(-np.minimum(np.exp(q), 1 - 1e-6)) - q


def stop(v: np.ndarray, b: float, n: float, bias: float = 0., quiet: float = 1e9, ons: np.ndarray | None = None, cut: float = 0.) -> float:
    """The most likely moment the singing stops: someone sings all the time before, nobody after, with the largest sum of log odds on both sides.

    quiet: after falling this far from the highest point the unit counts as finished; vocals after that belong to another person or another line.
    ons: "a unit starts here" per frame. Above cut, the next syllable has begun even if the lyrics do not show it.
    """
    f0, f1 = int(round(b * FPS)), int(round(n * FPS))
    best, at, total = 0., f0, 0.
    for f in range(f0, f1):
        if ons is not None and f > f0 + 5 and ons[f] > cut:
            return min(at, f) / FPS
        total += v[f] + bias
        if total > best:
            best, at = total, f + 1
        elif best - total > quiet:
            break
    return at / FPS


def finish(v: np.ndarray, a: float, b: float, n: float, quiet: float = 20., near: float = 0., bias: float = 0.) -> float:
    """Listen forward from the start of the unit. If there was no definite silence before the last phone, the unit lasts at least until the last phone; if there was, the last phone was aligned to some other sound behind it.

    near: gaps shorter than this before the next unit are closed.
    """
    f0, fb, f1 = int(round(a * FPS)), int(round(b * FPS)), int(round(n * FPS))
    best, at, total = 0., f0, 0.
    for f in range(f0, f1):
        total += v[f] + bias
        if total > best or f + 1 == fb:
            best, at = total, f + 1
        elif best - total > quiet:
            break
    return n if n - at / FPS < near else at / FPS


def score(rows: list[dict], p: np.ndarray) -> dict:
    e, last, n, gap = (np.array([r[k] for r in rows]) for k in ("e", "last", "n", "gap"))
    d = p - e
    real, tight = ~last & (gap > .3), ~last & (gap < .05)
    shown = ~last & (n - p > .15)
    out = {"in-mean": np.abs(d[~last]).mean(), "in<.1": np.mean(np.abs(d[~last]) <= .1), "in<.3": np.mean(np.abs(d[~last]) <= .3),
           "end-mean": np.abs(d[last]).mean(), "end-med": np.median(np.abs(d[last])), "end<.1": np.mean(np.abs(d[last]) <= .1), "end<.3": np.mean(np.abs(d[last]) <= .3),
           "early": np.mean(d[last] < -.3), "late": np.mean(d[last] > .3), "pause": np.mean(shown[real]) if real.any() else np.nan, "false gap": np.mean(shown[tight])}
    return out


def table(rows: list[dict], ways: dict) -> None:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["g"]].append(r)
    for g, v in groups.items():
        last = sum(r["last"] for r in v)
        print(f"\n{g}: units inside lines {len(v) - last}, at line ends {last}, followed by a pause {sum(not r['last'] and r['gap'] > .3 for r in v)}")
        for k, (name, way) in enumerate(ways.items()):
            s = score(v, np.array([way(r) for r in v]))
            if not k:
                print(" " * 30 + " ".join(f"{x:>6s}" for x in s))
            print(f"  {name:28s}" + " ".join(f"{x:8.3f}" if c in ("in-mean", "end-mean", "end-med") else f"{x:8.1%}" for c, x in s.items()))


def main() -> None:
    rows = gather(pathlib.Path(sys.argv[1]), "--hints" in sys.argv)
    cache = {}
    def v(r):
        if r["song"] not in cache:
            cache[r["song"]] = voiced(r["ph"]), np.exp(r["ph"][:, -1])
        return cache[r["song"]]
    ways = {"old rule: last phone + 0.3 s": lambda r: min(r["n"], r["b"] + .3)}
    ways["new rule"] = lambda r: finish(v(r)[0], r["a"], r["b"], r["n"], 20., .1)
    ways["native code"] = lambda r: r["app"]
    if "--all" in sys.argv:
        ways["from start, quiet 20"] = lambda r: stop(v(r)[0], r["a"], r["n"], 0., 20.)
        for q in (10., 20., 30., 40., 60.):
            ways[f"plus last phone, quiet {q:g}"] = lambda r, q=q: finish(v(r)[0], r["a"], r["b"], r["n"], q)
        for near in (.06, .1, .15, .2):
            ways[f"plus last phone, quiet 20, near {near:g}"] = lambda r, near=near: finish(v(r)[0], r["a"], r["b"], r["n"], 20., near)
        for bias in (.5, 1.):
            ways[f"plus last phone, quiet 20, near 0.1, shift{bias:g}"] = lambda r, bias=bias: finish(v(r)[0], r["a"], r["b"], r["n"], 20., .1, bias)
    table(rows, ways)
    if "--late" in sys.argv:
        for r in rows:
            p = stop(v(r)[0], r["a"], r["n"], 0., 20.)
            if abs(p - r["e"]) > .6 and not r["g"].startswith("val_"):
                print(r["g"], r["song"], "line end" if r["last"] else "inside", f"unit {r['s']:.2f}-{r['e']:.2f} last phone {r['b']:.2f} next unit {r['n']:.2f} result {p:.2f} error {p - r['e']:+.2f}")


if __name__ == "__main__":
    main()
