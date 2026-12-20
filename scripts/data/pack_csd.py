"""English part of CSD, the Children's Song Dataset (CC BY-NC-SA 4.0, Zenodo 4916302): one professional female singer, 50 songs in two keys each, start and end of every syllable.

  python scripts/data/pack_csd.py            # writes csd.i16 and csd.json in NLA_PACK, same format as gts
  python scripts/data/pack_csd.py count      # only count the phone symbols, to see whether any is unknown
The times of the phones inside a syllable are estimated from typical lengths (nla.phones.spread); those of the syllable come from the labels. clean_labels.py then uses the teacher to check that what is sung is what is written.
"""
from __future__ import annotations

import collections
import csv
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from nla.const import PACK, SR
from nla.paths import RAW
from nla.phones import SIL, cut, spread

SRC = RAW / "csd/CSD.zip"
# the corpus has its own phone symbols -> IPA, vowels spelled as for English in nla/phones.py. There is no documentation, so the mapping was worked out from the lyrics:
# ao is one, up, drum; oo is for, all, dog; eo is the unstressed the, a; er is her, girl
IPA = {"a": "a", "ae": "æ", "ai": "ai", "ao": "ə", "au": "au", "e": "ɛ", "ei": "ei", "eo": "ə", "er": "ɝ", "i": "ɪ", "ii": "i", "oo": "ɔ", "oi": "ɔi", "ou": "ou", "u": "ʊ", "uu": "u",
       "b": "b", "ch": "tʃ", "d": "d", "dh": "ð", "f": "f", "g": "ɡ", "h": "h", "hh": "h", "j": "dʒ", "jh": "dʒ", "k": "kʰ", "l": "l", "m": "m", "n": "n", "ng": "ŋ", "p": "pʰ",
       "r": "ɹ", "s": "s", "sh": "ʃ", "t": "tʰ", "th": "θ", "v": "v", "w": "w", "y": "j", "z": "z", "zh": "ʒ"}
GAP, LONG = .35, 14.0                                  # a pause this long ends the phrase; maximum phrase length in seconds


def rows(z: zipfile.ZipFile, name: str) -> list[tuple[float, float, str]]:
    return [(float(r["start"]), float(r["end"]), r["syllable"].strip()) for r in csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))) if r["syllable"].strip()]


def phones(syllable: str) -> list[int]:
    out: list[int] = []
    for p in syllable.split("_"):
        out += [q for q in cut(IPA[p]) if not out or out[-1] != q]
    return out


def song(job: tuple[str, str]) -> list:
    import soundfile as sf
    import soxr
    key, title = job
    with zipfile.ZipFile(SRC) as z:
        notes = rows(z, f"CSD/english/csv/{key}.csv")
        x, sr = sf.read(io.BytesIO(z.read(f"CSD/english/wav/{key}.wav")), dtype="float32", always_2d=True)
    x = soxr.resample(x.mean(1), sr, SR); total = len(x) / SR
    lines: list[list] = []
    for a, b, s in notes:
        if lines and a - lines[-1][-1][1] < GAP and b - lines[-1][0][0] < LONG:
            lines[-1].append((a, b, s))
        else:
            lines.append([(a, b, s)])
    out = []
    for k, l in enumerate(lines):
        lo = lines[k - 1][-1][1] if k else 0.0; hi = lines[k + 1][0][0] if k + 1 < len(lines) else total
        a, b = max(0.0, l[0][0] - min(.4, (l[0][0] - lo) / 2)), min(total, l[-1][1] + min(.6, (hi - l[-1][1]) / 2))
        if len(l) < 2 or b - a < .5:
            continue
        ph, words, t = [], [], 0.0
        for s, e, w in l:
            s, e = s - a, e - a
            if s - t > 1e-4:
                ph.append((SIL, t, s))
            words.append([round(s, 4), len(ph), 0]); ph += spread(phones(w), s, e - s); words[-1][2] = len(ph); t = e
        if b - a - t > 1e-4:
            ph.append((SIL, t, b - a))
        y = x[int(a * SR):int(b * SR)]; y = y * min(1.0, .9 / (np.abs(y).max() + 1e-6))
        out.append(({"singer": "csd", "song": "csd-" + title, "lang": "en", "n": len(y), "ph": [[int(p), round(s, 4), round(e, 4)] for p, s, e in ph], "words": words},
                    np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)))
    return out


def main() -> None:
    with zipfile.ZipFile(SRC) as z:
        titles = {k: v["songname"] for k, v in json.loads(z.read("CSD/english/metadata.json")).items()}
        use = collections.Counter(p for k in titles for _, _, s in rows(z, f"CSD/english/csv/{k}.csv") for p in s.split("_"))
    print(len(titles), " recordings, symbols", dict(use.most_common()))
    if new := sorted(set(use) - set(IPA)):
        raise SystemExit(f"unknown symbols {new}")
    if sys.argv[1:] == ["count"]:
        return
    idx, off = [], 0
    with open(PACK / "csd.part", "wb") as f, ThreadPoolExecutor(6) as pool:
        for lines in pool.map(song, sorted(titles.items())):
            for e, y in lines:
                f.write(y.tobytes()); idx.append(e | {"off": off}); off += len(y)
    (PACK / "csd.part").replace(PACK / "csd.i16")
    (PACK / "csd.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print(len({e["song"] for e in idx}), "songs", len(idx), "phrases", f"{off / SR / 3600:.2f} hours, {sum(len(e['words']) for e in idx)} syllables")


if __name__ == "__main__":
    main()
