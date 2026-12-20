"""Cantonese speech -> vocals that resemble singing, together with the teacher output and the time of every syllable. Pitch and rhythm are random; see nla/sing.py for why and how.

  python scripts/data/sing_yue.py 12                     # yue0.* -> yue.*, seventy percent become singing, thirty percent stay speech
  python scripts/data/sing_yue.py 4 --demo folder --limit 8  # only write a few wavs to listen to, speech and singing side by side
First nla/guide.py lets ZIPA listen with the known pronunciation. A high cost means text and recording do not match, and the segment is dropped.
In ph, 0 is nobody singing, 254 is "someone is singing, phone not stated", 255 is unsure.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from nla.const import FPS, PACK, SR
from nla.guide import guided, top_rows
from nla.sing import sing
from nla.zipa import SIZE, vocab

SUNG, LIMIT = .7, 9.0                                   # share turned into singing; maximum cost per syllable: the median is about 4.7 for the right text and about 16 for the wrong one
VOICED, UNSURE = 254, 255
VOWEL = {v for k, v in vocab().items() if k in set("aeiouyɔɛœʊɪ")}


def word_times(x: np.ndarray, units: list[list[int]], at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Start, settled rhyme and end of every syllable in seconds."""
    first = np.cumsum([0] + [len(u) for u in units])[:-1]
    start = np.maximum.accumulate(at[first] / FPS - .01).clip(0)
    core = np.array([at[f + next((k for k, q in enumerate(u) if q in VOWEL), 0)] for f, u in zip(first, units)]) / FPS + .05
    follow = np.r_[start[1:], len(x) / SR]
    vowel = np.minimum(np.maximum(core, start + .02), np.maximum(start + .02, follow - .03))
    level = np.sqrt(np.convolve(x ** 2, np.ones(320) / 320, "same"))[::80]         # one cell per 5 ms
    loud = level > .05 * np.quantile(level, .95)
    end = follow.copy()
    for i, (a, b) in enumerate(zip(vowel, follow)):
        k = np.flatnonzero(loud[int(a * 200):max(int(a * 200) + 1, int(b * 200))])
        if len(k) and (t := a + (k[-1] + 1) / 200) < b - .03:
            end[i] = t
    return start, vowel, np.maximum(end, vowel + .01)


def carry(q: np.ndarray, out: np.ndarray, src: np.ndarray, seconds: float) -> np.ndarray:
    """Move the teacher output to the new times. A held sound fires for two frames at its start and counts as blank afterwards; when compressed, a skipped frame with a phone is used."""
    m = int(seconds * FPS)
    row = np.clip((np.interp((np.arange(m) + .5) / FPS, out, src) * FPS).astype(int), 0, len(q) - 1)
    blank = np.zeros(q.shape[1], np.float32); blank[0] = 1
    y = np.empty((m, q.shape[1]), np.float32)
    prev, same = -1, 0
    for f, a in enumerate(row):
        if a == prev:
            same += 1
            y[f] = q[a] if same < 2 or q[a, 0] > .9 else blank
            continue
        y[f] = q[prev + 1 + int(q[prev + 1:a + 1, 0].argmin())] if a > prev + 1 else q[a]
        prev, same = a, 0
    return y


def work(job: tuple):
    e, seed, sung = job
    r = np.random.default_rng(seed)
    x = np.fromfile(PACK / "yue0.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768
    lp = np.fromfile(PACK / "yue0_full.f16", np.float16, e["frames"] * SIZE, offset=e["pos"] * SIZE * 2).reshape(-1, SIZE).astype(np.float32)
    flat = [q for u in e["units"] for q in u]
    g = guided(np.maximum(lp, -12), flat)
    cost = g[2] * len(flat) / len(e["units"]) if g else 99.0
    if cost > LIMIT:
        return cost, None
    q, at, _ = g
    start, vowel, end = word_times(x, e["units"], at)
    out = src = np.array([0.0, len(x) / SR])
    y = x
    if sung:
        try:
            y, out, src = sing(x, start, vowel, end, r)
        except ValueError:
            return cost, None
        q = carry(q, out, src, len(y) / SR)
    s, t = np.interp(start, src, out), np.interp(end, src, out)
    ph, at0 = [], 0.0
    for a, b in zip(s, t):
        if a > at0:
            ph.append([0 if a - at0 > .12 else UNSURE, at0, a])
        ph.append([VOICED, max(a, at0), b]); at0 = b
    ph.append([0, at0, len(y) / SR])
    words = [[round(float(a), 4), i, i + 1] for i, a in enumerate(s)]
    return cost, (np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16), top_rows(q), [[int(p), round(float(a), 4), round(float(b), 4)] for p, a, b in ph],
                  words, [round(float(b), 4) for b in t])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workers", type=int); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--demo", default="")
    a = ap.parse_args()
    es = json.loads((PACK / "yue0.json").read_text(encoding="utf-8")); z = np.load(PACK / "yue0_full.npz")
    assert z["size"] == (PACK / "yue0.i16").stat().st_size, "yue0 was packed again, the teacher has to listen again"
    voc = vocab()
    from nla.g2p import jyutping_ipa
    for e, p, n in zip(es, z["pos"], z["frames"]):                  # the spelling of readings may have changed, recompute it from the Jyutping
        e |= {"pos": int(p), "frames": int(n), "units": [[voc[c] for c in jyutping_ipa(j)] for j in e["jp"]]}
    r = np.random.default_rng(11)
    if a.limit:
        es = [es[i] for i in r.permutation(len(es))[:a.limit]]
    if a.demo:
        d = pathlib.Path(a.demo); d.mkdir(parents=True, exist_ok=True); note = []
        with ProcessPoolExecutor(a.workers) as pool:
            for k, (e, t, s) in enumerate(zip(es, pool.map(work, [(e, [5, k], False) for k, e in enumerate(es)]), pool.map(work, [(e, [5, k], True) for k, e in enumerate(es)]))):
                for tag, v in (("talk", t), ("sing", s)):
                    if v[1]:
                        sf.write(d / f"{k:02d}_{tag}.wav", v[1][0], SR)
                note.append({"k": k, "src": e["src"], "text": e["text"], "cost": round(t[0], 2), "start": s[1] and [w[0] for w in s[1][3]], "end": s[1] and s[1][4]})
        (d / "note.json").write_text(json.dumps(note, ensure_ascii=False, indent=0), encoding="utf-8"); print(len(note), "segments")
        return
    sung = r.random(len(es)) < SUNG
    idx, off, pos, lens, cost = [], 0, [], [], collections.defaultdict(list)
    with open(PACK / "yue.part", "wb") as f, open(PACK / "yue_t.part", "wb") as ft, ProcessPoolExecutor(a.workers) as pool:
        for k, (e, s, (c, v)) in enumerate(zip(es, sung, pool.map(work, [(e, [17, i], bool(sung[i])) for i, e in enumerate(es)], chunksize=16))):
            cost[e["src"]].append(c)
            if v:
                y, rows, ph, words, ends = v
                f.write(y.tobytes()); ft.write(rows.tobytes())
                idx.append({k: e[k] for k in ("singer", "song", "lang", "text", "units", "src")} | {"off": off, "n": len(y), "ph": ph, "words": words, "ends": ends, "sung": bool(s)})
                pos.append(sum(lens[-1:]) + (pos[-1] if pos else 0)); lens.append(len(rows)); off += len(y)
            if k % 4000 == 3999:
                print(k + 1, "/", len(es), f"{off / 57.6e6:.1f} hours", flush=True)
    (PACK / "yue.part").replace(PACK / "yue.i16"); (PACK / "yue_t.part").replace(PACK / "yue_t.u8")
    np.savez(PACK / "yue_t.npz", off=np.array([e["off"] for e in idx]), frames=np.array(lens), pos=np.array(pos), size=off * 2)
    (PACK / "yue.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    for s, c in cost.items():
        print(f"{s}: {len(c)} segments, cost per syllable " + " ".join(f"{q:.0%}:{np.quantile(c, q):.1f}" for q in (.05, .5, .9)) + f", text matches {np.mean(np.array(c) <= LIMIT):.1%}")
    print(f"written {len(idx)} segments {off / 57.6e6:.1f} hours, singing {sum(e['n'] for e in idx if e['sung']) / 57.6e6:.1f} hours, {len({e['singer'] for e in idx})} speakers")


if __name__ == "__main__":
    main()
