"""Pack M4Singer in the same format as gts. Reads straight from the archive without unpacking.

  python scripts/data/pack_m4.py --check data/m4_meta.json     # only check the label conversion
  python scripts/data/pack_m4.py                               # write m4.i16 and m4.json in NLA_PACK
"""
from __future__ import annotations

import io
import json
import pathlib
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

from nla.const import PACK
from nla.paths import DATA
from nla.phones import SIL, ZH_INIT, spread, zh_label

ZIP = DATA / "m4singer.zip"


def labels(x: dict) -> tuple[list, list]:
    """Returns (phones, syllables). A final without an initial before it starts a new syllable; a final repeated for a melisma is merged into the previous one."""
    ph, words, t, init, last = [], [], 0.0, None, None
    for p, d, slur in zip(x["phs"], x["ph_dur"], x["is_slur"]):
        if p.startswith("<"):
            ph.append((SIL, t, t + d)); init = last = None
        elif p in ZH_INIT:
            words.append([t, len(ph), 0])
            ph += spread(zh_label(p), t, d); init, last = p, None
        elif slur and last and last[0] == p:
            del ph[last[1]:]                         # the same final sung on several pitches: share its total time again
            ph += spread(zh_label(p, last[3] or ""), last[2], t + d - last[2])
        else:
            if init is None:
                words.append([t, len(ph), 0])
            last = (p, len(ph), t, init)
            ph += spread(zh_label(p, init or ""), t, d); init = None
        if words and not p.startswith("<"):
            words[-1][2] = len(ph)
        t += d
    return [(p, round(a, 4), round(b, 4)) for p, a, b in ph], [(round(a, 4), b, c) for a, b, c in words]


def check(meta: list[dict]) -> None:
    bad, order, hours, singers = [], 0, 0.0, {}
    for x in meta:
        ph, words = labels(x)
        chars = len(re.findall(r"[\u3400-\u9fff]", x["txt"]))
        if chars != len(words):
            bad.append((x["item_name"], chars, len(words), x["txt"][:20]))
        order += any(b < a for _, a, b in ph) or any(q[1] < p[2] - 1e-3 for p, q in zip(ph, ph[1:])) or abs(ph[-1][2] - sum(x["ph_dur"])) > 1e-2
        hours += sum(x["ph_dur"]) / 3600
        s = x["item_name"].split("#")[0]
        singers[s] = singers.get(s, 0) + sum(x["ph_dur"]) / 3600
    print(f"{len(meta)} segments {hours:.1f} hours, {len(singers)} singers {({k: round(v, 1) for k, v in singers.items()})}")
    print(f"syllable count differs from text {len(bad)} segments, for example {bad[:6]}; wrong order or total length {order} segments")


def read(b: bytes):
    import numpy as np
    import soundfile as sf
    import soxr
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    return np.clip(np.round(soxr.resample(x.mean(1), sr, 16000) * 32767), -32768, 32767).astype(np.int16)


def main() -> None:
    out = PACK; out.mkdir(parents=True, exist_ok=True)
    idx, off, why = [], 0, {"audio missing": 0, "length differs": 0, "syllable count differs": 0}
    with zipfile.ZipFile(ZIP) as z, open(out / "m4.i16.part", "wb") as f, ThreadPoolExecutor(6) as pool:
        meta = json.loads(z.read("m4singer/meta.json")); have = set(z.namelist())
        check(meta)
        for s in range(0, len(meta), 256):
            b = []
            for x in meta[s:s + 256]:
                a, n = x["item_name"].rsplit("#", 1)
                name = f"m4singer/{a}/{n}.wav"
                if name in have:
                    b.append((x, z.read(name)))       # zipfile checks the CRC while reading
                else:
                    why["audio missing"] += 1
            for (x, _), y in zip(b, pool.map(read, [q for _, q in b])):
                ph, words = labels(x)
                if abs(len(y) / 16000 - ph[-1][2]) > .15:
                    why["length differs"] += 1; continue
                if len(words) != len(re.findall(r"[\u3400-\u9fff]", x["txt"])):
                    why["syllable count differs"] += 1; continue
                f.write(y.tobytes())
                singer, song, _ = x["item_name"].split("#")
                idx.append({"singer": "m4-" + singer, "song": song, "lang": "zh", "off": off, "n": len(y), "ph": ph, "words": words}); off += len(y)
            if s // 256 % 10 == 9:
                print(s + 256, flush=True)
    (out / "m4.i16.part").replace(out / "m4.i16")
    (out / "m4.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print(f"written {len(idx)} segments {off / 57.6e6:.1f} hours, dropped {why}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--check":
        check(json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")))
    else:
        main()
