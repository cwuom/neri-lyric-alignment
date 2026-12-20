"""Lem singing corpus (wik_wav, CC BY 4.0): one singer, three timbres, all phone boundaries checked by hand. Only the English nonsense syllables are used; the Japanese part is not sung by a native speaker.

  python scripts/data/pack_lem.py            # writes lem.i16 and lem.json in NLA_PACK, same format as gts
Every string of syllables exists in 24 versions of pitch and timbre; only 8 of each are taken so that this one singer does not weigh too much.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from nla.const import PACK, SR
from nla.paths import RAW
from nla.phones import EN, SIL, VOWELS, cut, en_label, spread

SRC = RAW / "lem/utau/train-00000-of-00001.parquet"
MORE = {"ax": "ə", "dx": "ɾ", "rr": "ɝ", "mm": "m", "nn": "n", "nng": "ŋ"}
SILENT = {"SP", "AP", "cl"}                              # the other marks are glottal stops, breath and onset gestures with no clear sound, not taught


def ids(p: str) -> list[int]:
    if p in SILENT:
        return [SIL]
    if p in MORE:
        return cut(MORE[p])
    return en_label(p.upper()) if p.upper() in EN else [255]


def main() -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr

    def one(r: dict):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        ph, t = [], 0.0
        for p, d in zip(r["ph_seq"].split(), map(float, r["ph_dur"].split())):
            ph += spread(ids(p), t, d); t += d
        words = []                                       # one syllable is one unit, starting at the consonant before the vowel
        for k, (p, a, b) in enumerate(ph):
            if p in VOWELS and (k == 0 or ph[k - 1][0] not in VOWELS or b - a > .25):
                s = k - 1 if k and ph[k - 1][0] not in VOWELS and 0 < ph[k - 1][0] < 250 else k
                if words:
                    words[-1][2] = s
                words.append([round(ph[s][1], 4), s, len(ph)])
        y = soxr.resample(x.mean(1), sr, SR); y = y * min(1.0, .9 / (np.abs(y).max() + 1e-6))
        return {"singer": "lem-" + r["speaker"], "song": "lem-" + r["recording_key"], "lang": "en", "n": len(y), "ph": [[int(p), round(a, 4), round(b, 4)] for p, a, b in ph], "words": words}, \
            np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)
    rank = collections.defaultdict(list)
    f = pq.ParquetFile(SRC)
    for r in f.iter_batches(256, columns=["recording_key", "take", "speaker", "language"]):
        for d in r.to_pylist():
            if d["language"] == "en":
                rank[d["recording_key"]].append((hashlib.sha1(f"{d['speaker']}/{d['take']}".encode()).hexdigest(), d["speaker"], d["take"]))
    use = {(s, t) for v in rank.values() for _, s, t in sorted(v)[:8]}
    idx, off, odd = [], 0, collections.Counter()
    with open(PACK / "lem.part", "wb") as out, ThreadPoolExecutor(4) as pool:
        for b in f.iter_batches(64, columns=["recording_key", "take", "speaker", "language", "ph_seq", "ph_dur", "audio"]):
            for e, y in pool.map(one, [d for d in b.to_pylist() if (d["speaker"], d["take"]) in use and d["language"] == "en"]):
                out.write(y.tobytes()); idx.append(e | {"off": off}); off += len(y)
                odd["seconds not taught"] += sum(t - s for p, s, t in e["ph"] if p == 255)
    (PACK / "lem.part").replace(PACK / "lem.i16")
    (PACK / "lem.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print(len(idx), "segments", len(rank), " syllable strings", f"{off / 3600 / SR:.2f} hours, {sum(len(e['words']) for e in idx)} syllables", {k: round(v) for k, v in odd.items()})


if __name__ == "__main__":
    main()
