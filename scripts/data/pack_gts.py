"""Pack GTSinger into one large 16 kHz mono file plus an index; training reads it memory-mapped.

Writes to NLA_PACK: gts.i16 (int16) and gts.json:
  {singer, song, lang, off, n, ph: [[phone, start, end], ...], words: [[start, first phone, last phone], ...]}
"""
from __future__ import annotations

import collections
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import soxr

from get_hf import local_name
from nla.const import PACK
from nla.paths import DATA
from nla.phones import PHONES, SIL, en_label, ja_label, spread, zh_label

ROOT = DATA / "gtsinger"
KEEP = ("Control_Group", "Breathy_Group", "Glissando_Group", "Falsetto_Group", "Mixed_Voice_Group", "Pharyngeal_Group", "Vibrato_Group")


def labels(x: dict) -> tuple[list, list]:
    ph, words, t = [], [], 0.0
    raw = [p.rsplit("_", 1)[0] if not p.startswith("<") else p for p in x["ph"]]
    lang = x["language"]
    k = 0
    for wi in range(len(x["txt"])):
        j = k
        while j < len(raw) and x["ph2words"][j] == wi:
            j += 1
        seq = []
        for i in range(k, j):                   # a phone sung on several pitches is repeated in the labels, merge it
            if seq and seq[-1][0] == raw[i]:
                seq[-1][1] += x["ph_durs"][i]
            else:
                seq.append([raw[i], x["ph_durs"][i]])
        a = len(ph)
        for q, (p, d) in enumerate(seq):
            if p.startswith("<"):
                ph.append((SIL, t, t + d))
            else:
                prev = seq[q - 1][0] if q else ""
                nxt = seq[q + 1][0] if q + 1 < len(seq) else ""
                ids = zh_label(p, prev) if lang == "Chinese" else en_label(p) if lang == "English" else ja_label(p, nxt)
                if ids:
                    ph += spread(ids, t, d)
                elif len(ph) > a:
                    ph[-1] = (ph[-1][0], ph[-1][1], t + d)
            t += d
        if len(ph) > a and ph[a][0] != SIL:
            words.append((round(ph[a][1], 4), a, len(ph)))
        k = j
    return [(p, round(s, 4), round(e, 4)) for p, s, e in ph], words


def read(fn: str) -> np.ndarray:
    x, sr = sf.read(str(ROOT / local_name(fn)), dtype="float32", always_2d=True)
    y = soxr.resample(x.mean(1), sr, 16000)
    return np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)


def main() -> None:
    out = PACK; out.mkdir(parents=True, exist_ok=True)
    meta = []
    for lang in ("Chinese", "English", "Japanese"):
        meta += json.loads((ROOT / "processed" / lang / "metadata.json").read_text(encoding="utf-8"))
    meta = [x for x in meta if x["item_name"].split("#")[4] in KEEP]
    have = [x for x in meta if (ROOT / local_name(x["wav_fn"])).exists()]
    print(f"{len(have)}/{len(meta)} segments", flush=True)
    idx, off, bad = [], 0, 0
    use = collections.Counter()
    with open(out / "gts.i16.part", "wb") as f, ProcessPoolExecutor(8) as pool:
        for i, (x, y) in enumerate(zip(have, pool.map(read, [q["wav_fn"] for q in have], chunksize=32))):
            ph, words = labels(x)
            if abs(len(y) / 16000 - ph[-1][2]) > .15:
                bad += 1
                continue
            f.write(y.tobytes())
            for p, s, e in ph:
                use[p] += e - s
            idx.append({"singer": x["singer"], "song": x["item_name"].split("#")[3], "lang": {"Chinese": "zh", "English": "en", "Japanese": "ja"}[x["language"]],
                        "off": off, "n": len(y), "ph": ph, "words": words})
            off += len(y)
            if i % 2000 == 1999:
                print(i + 1, flush=True)
    (out / "gts.i16.part").replace(out / "gts.i16")
    (out / "gts.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    tot = sum(use.values())
    print(f"written {len(idx)} segments {off / 16000 / 3600:.2f} hours, dropped for wrong length {bad} segments")
    print("share of each phone", " ".join(f"{PHONES[p]}:{v / tot:.2%}" for p, v in use.most_common()), "unused", [p for i, p in enumerate(PHONES) if i not in use])


if __name__ == "__main__":
    main()
