"""Pack the parts of full-length FMA tracks that contain vocals as training data, and mark rap and electronic music. The same tracks as in fma.json (CC0, public domain, CC BY), whole songs instead of 30-second clips.

The validation split of the 30-second clips is kept: songs that were validation stay out of training and the other way round, otherwise old and new models could not be compared.
  python scripts/data/pack_full.py 10          # 10 processes
Reads data/fma/full.jsonl (scripts/data/collect_vocals.py) and writes to NLA_PACK: song_inst.i16, song_voc.i16 (same offsets) and song.json: {id, split, kind, off, n, voiced}
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import soxr

from nla.paths import FMA, PACK

META = FMA / "fma_metadata/tracks.csv"
HIPHOP, ELECTRONIC = 21, 15                     # top-level FMA genre ids; genres_all contains all parents
SHORT, GAP, PAD, MIN_VOICED, MAX_LEN = 30, 8, 3, 6, 1200


def kinds() -> dict[int, str]:
    csv.field_size_limit(2 ** 31 - 1)
    with open(META, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        a, b = next(r), next(r); next(r)
        col = {(x, y): i for i, (x, y) in enumerate(zip(a, b))}
        top, every = col["track", "genre_top"], col["track", "genres_all"]
        out = {}
        for x in r:
            g = json.loads(x[every]) if x[every] else []
            out[int(x[0])] = "hiphop" if HIPHOP in g or x[top] == "Hip-Hop" else "electronic" if ELECTRONIC in g or x[top] == "Electronic" else "other"
    return out


def segments(act: list[int], total: float) -> list[tuple[float, float, int]]:
    """Passages with vocals (start second, end second, seconds of vocals). Split where the gap is too long; every passage has at least 30 seconds."""
    v = np.flatnonzero(np.array(act) > -45)
    if not len(v):
        return []
    cuts = np.flatnonzero(np.diff(v) > GAP)
    out = []
    for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts, len(v) - 1]):
        if b - a + 1 < MIN_VOICED:
            continue
        s, e = max(0.0, v[a] - PAD), min(total, v[b] + 1 + PAD)
        if e - s < SHORT:
            s = max(0.0, min(s - (SHORT - e + s) / 2, total - SHORT)); e = min(total, s + SHORT)
        if out and s < out[-1][1]:
            out[-1] = (out[-1][0], e, out[-1][2] + int(b - a + 1))
        elif e - s >= 24:
            out.append((s, e, int(b - a + 1)))
    return out


def work(d: dict):
    try:
        segs = segments(d["act"], d["frames"] / 44100)
        if not segs:
            return [], "too few vocals"
        x, sr = sf.read(str(FMA / d["src"]), dtype="float32", always_2d=True)
        x = x.mean(1)
        v, vs = sf.read(str(FMA / d["vocals"]), dtype="float32", always_2d=True)
        v = v.mean(1)
        if sr != vs:
            x = soxr.resample(x, sr, vs)
        if abs(len(x) - len(v)) > .1 * vs:
            return [], "length mismatch"
        n = min(len(x), len(v)); x, v = x[:n], v[:n]
        i = x - v
        if np.sqrt(np.mean(i ** 2)) > 1.05 * np.sqrt(np.mean(x ** 2)) + 1e-4:
            return [], "louder after subtraction"
        out = []
        for s, e, voiced in segs:
            a, b = int(s * vs), min(n, int(e * vs))
            if b - a >= 24 * vs:
                out.append((voiced, *(np.clip(np.round(soxr.resample(y[a:b], vs, 16000) * 32767), -32768, 32767).astype(np.int16) for y in (i, v))))
        return out, "" if out else "too short"
    except Exception as e:  # noqa: BLE001 a few damaged files do not stop the batch
        return [], type(e).__name__


def main() -> None:
    num = lambda s: int(s.split("/")[-1])
    split = {num(d["id"]): (d["split"], d["license"]) for d in json.loads((PACK / "fma.json").read_text(encoding="utf-8"))}
    items = [json.loads(l) for l in open(FMA / "full.jsonl", encoding="utf-8")]
    items = [d for d in items if num(d["id"]) in split and d["frames"] / 44100 <= MAX_LEN]
    kind = kinds()
    idx, off, why = [], 0, collections.Counter()
    with open(PACK / "song_inst.i16.part", "wb") as fi, open(PACK / "song_voc.i16.part", "wb") as fv, ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for k, (d, (segs, e)) in enumerate(zip(items, pool.map(work, items, chunksize=4))):
            why[e] += bool(e)
            for voiced, i, v in segs:
                fi.write(i.tobytes()); fv.write(v.tobytes())
                idx.append({"id": d["id"], "split": split[num(d["id"])][0], "license": split[num(d["id"])][1], "kind": kind.get(num(d["id"]), "other"), "off": off, "n": len(i), "voiced": voiced})
                off += len(i)
            if k % 500 == 499:
                print(f"{k + 1}/{len(items)} tracks, {off / 57.6e6:.1f} hours", flush=True)
    for n in ("song_inst.i16", "song_voc.i16"):
        (PACK / (n + ".part")).replace(PACK / n)
    (PACK / "song.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print("not used: ", dict(why))
    for s in ("train", "val"):
        for g in ("hiphop", "electronic", "other"):
            q = [e for e in idx if e["split"] == s and e["kind"] == g]
            print(f"{s} {g}: {len({e['id'] for e in q})} tracks {len(q)} segments {sum(e['n'] for e in q) / 57.6e6:.1f} hours, with vocals {sum(e['voiced'] for e in q) / 3600:.1f} hours")


if __name__ == "__main__":
    main()
