"""How good is the result the app would show? Aligns the stored exams (scripts/eval/run_exams.py) with the app's C++ aligner and counts lines and words. Runs on the CPU.

  python scripts/eval/judge.py exams/t8                      # one model
  python scripts/eval/judge.py exams/t8 exams/t13            # one model next to both models checking each other
Every song is aligned with line times and without. Line times are made from the reference: shifted as a whole by up to 3 seconds, every line a little off, and in the a-cappella sets 8% of the lines plainly wrong.
A line is right when it is shown word by word and its start is within one second; "wrong" counts the lines that are shown although they are further off or not in the audio at all. Words count when they start within 0.3 seconds.
Besides the unchanged songs there are three kinds of damage: a piece of 12 to 35 seconds cut out of the audio, lines of another song mixed into the lyrics, and the lyrics of another song altogether.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pathlib
from typing import NamedTuple

import numpy as np

from nla import app
from nla.const import FPS
from nla.zipa import SIZE

SETS = ("fresh", "mix8", "mix11", "slur", "mus", "mus3", "mus6", "mus9")
WHOLE, HALF, GONE = 0, 1, 2                        # how much of a line is in the audio


class Case(NamedTuple):
    kind: str                                      # plain, cut, mixed or other: what was done to the song
    group: str
    heard: list[np.ndarray]                        # per model [frames, symbols + 1]; the last column is the log odds of someone singing
    units: list
    ref: list                                      # start of every unit in seconds, None when it is not in the audio
    state: list[int]
    times: np.ndarray                              # line times given to the aligner


def folder(root: pathlib.Path, name: str) -> pathlib.Path:
    return next((root / name).glob("*/simulated_heavy")) if name == "slur" else root / name


def songs(root: pathlib.Path, name: str) -> list[tuple]:
    """(group, frame scores, units, start times); units without a pronunciation are left out."""
    d, out = folder(root, name), []
    for k, s in enumerate(json.loads((d / "index.json").read_text(encoding="utf-8"))):
        if "ref" not in s:
            continue
        z = np.load(d / f"{k:03d}.npz"); lp = z["lp"].astype(np.float32)
        if "v" in z.files:
            lp = np.concatenate([lp, z["v"][:, None].astype(np.float32)], 1)
        keep = [[(u, t) for u, t in zip(l, q) if u] for l, q in zip(s["units"], s["ref"])]; keep = [l for l in keep if l]
        out.append((s["group"], lp, [[u for u, _ in l] for l in keep], [[t for _, t in l] for l in keep], k))
    return out


def damaged(songs_: list[tuple]) -> list[Case]:
    """The a-cappella sets: every song unchanged and in its damaged versions. The random choices do not depend on the model."""
    def grams(units: list, n: int = 10) -> set:
        p = [x for l in units for u in l for x in u]; return {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    seen = [grams(s[2]) for s in songs_]
    same = lambda a, b: len(seen[a] & seen[b]) > .1 * min(len(seen[a]), len(seen[b]))      # one song by two singers is not "another song"
    r, out = np.random.default_rng(7), []
    fits = lambda lp, units: len(lp) > 2 * sum(len(u) for l in units for u in l) + 400
    for k, (g, lp, units, ref, _) in enumerate(songs_):
        st, full = np.array([l[0] for l in ref]), [WHOLE] * len(ref)
        out.append(Case("plain", g, [lp], units, ref, full, st))
        for _ in range(3):
            n = int(r.uniform(12, 35) * FPS); a = int(r.integers(int(st[0] * FPS), max(int(st[0] * FPS) + 1, len(lp) - n)))
            cut = np.concatenate([lp[:a], lp[a + n:]]); gone = [[a <= t * FPS < a + n for t in l] for l in ref]
            truth = [[None if x else (t - n / FPS if t * FPS >= a + n else t) for t, x in zip(l, z)] for l, z in zip(ref, gone)]
            if fits(cut, units):
                out.append(Case("cut", g, [cut], units, truth, [GONE if all(z) else HALF if any(z) else WHOLE for z in gone], st))
            o = (k + int(r.integers(1, len(songs_)))) % len(songs_); ou = songs_[o][2]
            m, at = int(r.integers(2, 7)), int(r.integers(0, len(units) + 1)); b = int(r.integers(0, max(1, len(ou) - m))); extra = ou[b:b + m]
            lo, hi = (st[at - 1] if at else 0.0), (st[at] if at < len(st) else st[-1] + 4 * m)
            if not same(k, o):
                out.append(Case("mixed", g, [lp], units[:at] + extra + units[at:], ref[:at] + [[None] * len(x) for x in extra] + ref[at:], full[:at] + [GONE] * len(extra) + full[at:],
                                np.concatenate([st[:at], lo + (hi - lo) * np.arange(1, len(extra) + 1) / (len(extra) + 1), st[at:]])))
        for _ in range(3):
            o = (k + int(r.integers(1, len(songs_)))) % len(songs_); _, _, ou, oref, _ = songs_[o]
            if not same(k, o) and fits(lp, ou):
                out.append(Case("other", g, [lp], ou, [[None] * len(l) for l in ou], [GONE] * len(ou), np.array([l[0] for l in oref])))
    r, noisy = np.random.default_rng(3), []
    for c in out:
        n = len(c.times); wrong = (r.random(n) < .08) * r.choice([-1, 1], n) * r.uniform(1.5, 6, n); shift = r.uniform(-3, 3)
        noisy.append(c._replace(times=np.maximum.accumulate(c.times + shift + r.normal(0, .15, n) + wrong)))
    return noisy


def plain(songs_: list[tuple]) -> list[Case]:
    """Real songs and the language exams: only the unchanged songs."""
    out = []
    for g, lp, units, ref, k in songs_:
        st, r = np.array([l[0] for l in ref]), np.random.default_rng(k)
        out.append(Case("plain", g, [lp], units, ref, [WHOLE] * len(ref), np.maximum.accumulate(st + r.uniform(-3, 3) + r.normal(0, .15, len(st)))))
    return out


def cases(roots: list[pathlib.Path], name: str) -> list[Case]:
    made = [(plain if name.startswith("mus") or name == "languages" else damaged)(songs(root, name)) for root in roots]
    assert len({len(x) for x in made}) == 1, "the models did not sit the same exam"
    for q in zip(*made):
        assert all(x.units == q[0].units and np.allclose(x.times, q[0].times) for x in q), "the models did not sit the same exam"
    return [q[0]._replace(heard=[x.heard[0] for x in q]) for q in zip(*made)]


def mark(c: Case) -> list[tuple]:
    """Per line (kind, group, with line times, units, [(shown, wrong, units within 0.3 s) for the first model alone and for both])."""
    split = lambda lp: (lp[:, :SIZE], lp[:, SIZE] if lp.shape[1] > SIZE else None)
    heard, rows = [split(x) for x in c.heard], []
    for times in (c.times, None):
        got = [app.align(c.units, heard[0], starts=times)] + ([app.align(c.units, *heard, starts=times)] if len(heard) > 1 else [])
        for j, ref in enumerate(c.ref):
            o = []
            for start, _, _, shown, _ in got:
                e = [abs(x - y) for x, y in zip(start[j], ref) if y is not None]
                off = abs(start[j][0] - ref[0]) if ref[0] is not None else np.median(e) if e else None
                o.append((bool(shown[j]), bool(c.state[j] == GONE or off is None or off > 1), int(sum(x <= .3 for x in e))))
            rows.append((c.kind, c.group, times is not None, sum(y is not None for y in ref), o))
    return rows


def show(title: str, rows: list[tuple]) -> None:
    if not rows:
        return
    n, words, out = len(rows), max(1, sum(r[3] for r in rows)), []
    for k in range(len(rows[0][4])):
        o = [r[4][k] for r in rows]
        out.append((100 * sum(s and not w for s, w, _ in o) / n, sum(s and w for s, w, _ in o), 100 * sum(x for *_, x in o) / words))
    print(f"  {title:24} {n:5} lines | right " + " -> ".join(f"{x[0]:.1f}%" for x in out) + " | wrong " + " -> ".join(str(x[1]) for x in out) + " | words within 0.3 s " + " -> ".join(f"{x[2]:.1f}%" for x in out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exams", type=pathlib.Path, nargs="+", help="folder written by run_exams.py, one or two")
    ap.add_argument("--sets", nargs="*", default=[*SETS, "languages"])
    ap.add_argument("--save", default="", help="store the counts of every line as json")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if len(a.exams) > 2:
        ap.error("at most two models")
    app.library(); data = {}
    for name in a.sets:
        if not (a.exams[0] / name).exists():
            print("no", name); continue
        with cf.ThreadPoolExecutor(a.threads) as pool:
            data[name] = [r for q in pool.map(mark, cases(a.exams, name)) for r in q]
    for timed in (True, False):
        print("with line times" if timed else "without line times")
        every = [r for s in data if s in SETS for r in data[s] if r[2] == timed]
        show("all sets", [r for r in every if r[0] == "plain"])
        show("wrong or missing lyrics", [r for r in every if r[0] != "plain"])
        for s in data:
            if s in SETS:
                show(s, [r for r in data[s] if r[0] == "plain" and r[2] == timed])
        for g in dict.fromkeys(r[1] for r in data.get("languages", [])):
            show(g, [r for r in data["languages"] if r[1] == g and r[2] == timed])
    if a.save:
        pathlib.Path(a.save).write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    main()
