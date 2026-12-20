"""Repair held notes that the singing labels mark as "nobody sings": breath has no pitch and a held note does, so the sound itself tells them apart without a model.

  python scripts/data/fix_held.py <packed folder> <source, e.g. gts> [--out new.json] [--sample segments per language]

When a vowel or nasal is followed by "nobody sings" but the sound still has pitch and is not clearly quieter, the phone is extended until the pitch breaks off.
What remains marked as silent although it has pitch cannot be assigned to a phone; it becomes "unsure" (255) and is neither taught nor penalised.
Without --out it only prints the state before and after the repair.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nla.phones import ID, SIL, VOWELS

HOP, WIN, LAG = 160, 640, np.array([16, 267])     # 10 ms per frame over a 40 ms window; pitch from 60 to 1000 Hz
PITCHED, QUIET = .6, 25.0                          # minimum periodicity; this many decibels below the vowels of the song no longer counts as singing
GAP, LEAST = 3, 5                                  # gaps of up to 30 ms do not count as a break; extensions below 50 ms are not applied
UNSURE, DOUBT = 255, 10                            # remaining pitched places of 100 ms or more count as unsure
HOLD = VOWELS | {ID[p] for p in ("m", "n", "ŋ", "ɴ", "l", "ɻ", "ɹ")}


def pitched(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every 10 ms: periodicity (0 to 1) and loudness (dB)."""
    n, size = max(1, len(x) // HOP), WIN + LAG[1]
    pad = np.concatenate([np.zeros(size // 2, np.float32), x, np.zeros(size, np.float32)])
    f = np.lib.stride_tricks.sliding_window_view(pad, size)[::HOP][:n]
    f = f - f.mean(1, keepdims=True)
    spec = np.conj(np.fft.rfft(f[:, :WIN], 2048)) * np.fft.rfft(f, 2048)
    corr = np.fft.irfft(spec, 2048)[:, LAG[0]:LAG[1] + 1]
    e = np.cumsum(np.pad(f.astype(np.float64) ** 2, ((0, 0), (1, 0))), 1)
    own, lags = e[:, WIN], np.arange(LAG[0], LAG[1] + 1)
    other = e[:, lags + WIN] - e[:, lags]
    return (corr / np.sqrt(own[:, None] * other + 1e-9)).max(1), 10 * np.log10(own / WIN + 1e-9)


def runs(on: np.ndarray) -> list[list[int]]:
    """Pitched stretches [start, end), joined across very short breaks."""
    d, out = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])), []
    for a, b in zip(d[::2].tolist(), d[1::2].tolist()):
        if out and a - out[-1][1] <= GAP:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def fix(e: dict, x: np.ndarray) -> tuple[list, list, dict]:
    per, db = pitched(x)
    ph, cut = [list(p) for p in e["ph"]], lambda p: slice(int(p[1] * 100), max(int(p[1] * 100) + 1, int(p[2] * 100)))
    v = [db[cut(p)] for p in ph if p[0] in VOWELS]
    ref = np.median(np.concatenate(v)) if v else 0.0
    on = (per > PITCHED) & (db > ref - QUIET)
    s = collections.Counter()

    def look(tag: str, q: list) -> None:
        for p in q:
            if p[0] in VOWELS:
                s["vowel" + tag] += 1; s["short_vowel" + tag] += p[2] - p[1] <= .051
            elif p[0] == SIL and p is not q[0]:
                s["silent" + tag] += p[2] - p[1]; s["silent_loud" + tag] += (db[cut(p)] > ref - 15).sum() / 100; s["silent_pitched" + tag] += on[cut(p)].sum() / 100

    look("before", ph)
    for i in range(1, len(ph)):
        if ph[i][0] != SIL or ph[i - 1][0] == SIL:
            continue
        j = i
        while j + 1 < len(ph) and ph[j + 1][0] == SIL:
            j += 1
        a, b = int(round(ph[i][1] * 100)), min(int(round(ph[j][2] * 100)), len(on))
        end, gap = a, 0
        for k in range(a, b):
            gap = 0 if on[k] else gap + 1
            if gap > GAP:
                break
            if on[k]:
                end = k + 1
        if end - a < LEAST:
            continue
        if ph[i - 1][0] not in HOLD:
            s["cannot_extend"] += (end - a) / 100
            continue
        t = ph[j][2] if b - end < 2 else end / 100
        s["extended"] += t - ph[i][1]; s["extensions"] += 1; s["extended_whole"] += t == ph[j][2]; s["over_half_second"] += t - ph[i][1] > .5
        ph[i - 1][2] = t
        for q in range(i, j + 1):
            ph[q][1], ph[q][2] = max(ph[q][1], t), max(ph[q][2], t)
    new, at = [], []                                                # drop the silences that have been used up completely, split off the unsure parts, and renumber the phones inside the units
    for p in ph:
        at.append(len(new))
        if p[0] != SIL:
            new.append(p)
            continue
        t, a = p[1], int(round(p[1] * 100))
        for u, v in runs(on[a:int(round(p[2] * 100))]):
            if v - u >= DOUBT:
                new += [[SIL, t, p[1] + u / 100], [UNSURE, p[1] + u / 100, min(p[2], p[1] + v / 100)]]; t = new[-1][2]
                s["unsure"] += t - new[-1][1]
        new.append([SIL, t, p[2]])
    at.append(len(new))
    keep = [p[2] - p[1] > 1e-6 or p[0] != SIL for p in new]
    kept = np.cumsum([0] + keep)
    words = [[w[0], int(kept[at[w[1]]]), int(kept[at[w[2]]])] for w in e["words"]]
    ph = [[p[0], round(p[1], 4), round(p[2], 4)] for p, k in zip(new, keep) if k]
    look("after", ph)
    return ph, words, s


def job(q: tuple) -> list:
    path, es = q
    out = []
    with open(path, "rb") as f:
        for e in es:
            f.seek(e["off"] * 2)
            out.append(fix(e, np.frombuffer(f.read(e["n"] * 2), np.int16).astype(np.float32) / 32768))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("src"); ap.add_argument("--out"); ap.add_argument("--sample", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--langs", default="", help="only repair these languages, comma separated; all of them by default")
    a = ap.parse_args(); R = pathlib.Path(a.pack)
    es = json.loads((R / f"{a.src}.json").read_text(encoding="utf-8")); lang = [e.get("lang", "zh") for e in es]
    r, pick = np.random.default_rng(1), []
    for l in dict.fromkeys(lang):
        q = [i for i, z in enumerate(lang) if z == l and (not a.langs or l in a.langs.split(","))]
        pick += sorted(r.permutation(q)[:a.sample].tolist()) if a.sample else q
    B = [pick[i:i + 64] for i in range(0, len(pick), 64)]; tot = collections.defaultdict(collections.Counter)
    with ProcessPoolExecutor(a.workers) as pool:
        for b, res in zip(B, pool.map(job, [(str(R / f"{a.src}.i16"), [es[i] for i in b]) for b in B])):
            for i, (ph, words, s) in zip(b, res):
                tot[lang[i]].update(s)
                assert all(ph[w[1]][0] == es[i]["ph"][o[1]][0] and w[2] - w[1] >= 1 for w, o in zip(words, es[i]["words"]))
                es[i] = es[i] | {"ph": ph, "words": words}
    for l, s in tot.items():
        f = lambda t: f"silent {s['silent' + t]:.0f} s, loud {s['silent_loud' + t] / max(s['silent' + t], 1):.1%}, pitched {s['silent_pitched' + t] / max(s['silent' + t], 1):.1%}, short vowels {s['short_vowel' + t] / max(s['vowel' + t], 1):.1%}"
        print(f"{l}\n  before {f('before')}\n  after {f('after')}\n  extended {s['extensions']} places, total {s['extended']:.0f} s, entirely held notes {s['extended_whole']} places, over half a second {s['over_half_second']} places; after a consonant, cannot extend {s['cannot_extend']:.0f} s; unsure {s['unsure']:.0f} seconds", flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(es, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
