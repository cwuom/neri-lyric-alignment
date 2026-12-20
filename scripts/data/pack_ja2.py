"""Japanese a-cappella singing: 御丹宮くるみ and おふとんP. Full recordings with the start and end of every phone, cut into phrases at pauses; same format as gts.

  python scripts/data/pack_ja2.py            # writes ja2.i16 and ja2.json in NLA_PACK, plus units for nla/guide.py
Both use sinsy romaji. Capital vowels are devoiced and have no pitch; they are marked "unsure" and not taught.
"""
from __future__ import annotations

import collections
import json
import pathlib
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nla.const import PACK
from nla.paths import RAW
from nla.phones import PHONES, SIL, cut
from nla.zipa import SUB, vocab

R = RAW
SETS = {"kurumi": "kurumi/ONIKU_KURUMI_UTAGOE_DB.zip", "ofuton": "ofuton/OFUTON_P_UTAGOE_DB.zip"}
QUIET = {"pau", "sil", "br", "SP", "AP", "exh", "xx", "silB", "silE"}
# IPA of the consonants, spelled like the kana table in nla/g2p.py; j before a vowel is a palatalised sound
CONS = {"k": "k", "g": "ɡ", "s": "s", "sh": "ɕ", "z": "z", "j": "dʑ", "t": "t", "ch": "tɕ", "ts": "ts", "d": "d", "n": "n", "h": "h", "f": "ɸ", "b": "b", "p": "p",
        "m": "m", "y": "j", "r": "ɾ", "w": "w", "v": "b", "ky": "kj", "gy": "ɡj", "ny": "ɲj", "hy": "çj", "by": "bj", "py": "pj", "my": "mj", "ry": "ɾj", "ty": "tj",
        "dy": "dj", "kw": "kw", "gw": "ɡw", "fy": "ɸj", "vy": "bj"}
VOW = {"a": "a", "i": "i", "u": "ɯ", "e": "e", "o": "o"}
GAP, LONG = .35, 14.0                                  # a pause this long ends the phrase; maximum phrase length in seconds


def plain(i: zipfile.ZipInfo) -> str:
    if i.flag_bits & 0x800:
        return i.filename
    try:
        return i.filename.encode("cp437").decode("cp932")
    except UnicodeError:
        return i.filename


def read_lab(b: bytes) -> list[list]:
    out = []
    for l in b.decode("utf-8-sig", "replace").splitlines():
        q = l.split()
        if len(q) >= 3:
            out.append([q[2], float(q[0]), float(q[1])])
    k = 1e-7 if out and out[-1][2] > 1e5 else 1.0       # units of 100 nanoseconds, some files use seconds
    return [[p, a * k, b * k] for p, a, b in out]


def moras(lab: list[list]) -> list[dict]:
    """Labels -> morae: {ph: [[phone id, start, end]], ipa, s, e}; silence is the gap between None entries."""
    out, cons = [], []
    for p, a, b in lab:
        if p in QUIET or p in ("cl", "gs", "vf"):
            cons = []
            if p == "cl" and out and a - out[-1]["e"] < .02:     # geminate: the mouth is closed, there is no sound, and it is not a pause either
                out[-1]["hold"] = b
            continue
        v = p.lower()
        if p == "N":
            out.append({"ph": [["ɴ", a, b]], "ipa": "ɴ", "s": a, "e": b}); cons = []
        elif v in VOW:
            lead = "".join(c[0] for c in cons)
            if v == "i":
                lead = lead.replace("ɲj", "ɲ").replace("h", "ç") if lead in ("h", "ɲj") else lead
            s = cons[0][1] if cons else a
            out.append({"ph": [*cons, [VOW[v] if p == v else "?", a, b]], "ipa": (("ɲ" if lead == "n" and v == "i" else lead) + VOW[v]), "s": s, "e": b}); cons = []
        elif p in CONS:
            cons.append([CONS[p], a, b])
        else:
            raise KeyError(p)
    return out


def load(job: tuple) -> tuple[list, collections.Counter]:
    import io

    import soundfile as sf
    import soxr
    src, zname, wav, lab, song = job
    bad = collections.Counter()
    try:
        with zipfile.ZipFile(R / zname) as z:
            ms = moras(read_lab(z.read(lab)))
            x, sr = sf.read(io.BytesIO(z.read(wav)), dtype="float32", always_2d=True)
    except KeyError as e:
        return [], collections.Counter({f"unknown spelling {e}": 1})
    x = soxr.resample(x.mean(1), sr, 16000)
    lines: list[list[dict]] = []
    for m in ms:
        if lines and m["s"] - lines[-1][-1].get("hold", lines[-1][-1]["e"]) < GAP and m["e"] - lines[-1][0]["s"] < LONG:
            lines[-1].append(m)
        else:
            lines.append([m])
    voc, out = vocab(), []
    for k, l in enumerate(lines):
        lo = lines[k - 1][-1]["e"] if k else 0.0; hi = lines[k + 1][0]["s"] if k + 1 < len(lines) else len(x) / 16000
        a, b = max(0.0, l[0]["s"] - min(.4, (l[0]["s"] - lo) / 2)), min(len(x) / 16000, l[-1]["e"] + min(.6, (hi - l[-1]["e"]) / 2))
        if len(l) < 2:
            bad["too short"] += 1; continue
        ph, words, t = [], [], 0.0
        for m in l:
            s = m["s"] - a
            if s - t > 1e-4:
                ph.append([SIL, t, s])
            words.append([round(s, 4), len(ph), 0])
            for p, u, v in m["ph"]:
                ids = [255] if p == "?" else cut(p.replace("ɲ", "n"))
                w = (v - u) / len(ids)
                ph += [[q, u - a + w * j, u - a + w * (j + 1)] for j, q in enumerate(ids)]
            words[-1][2] = len(ph); t = m["e"] - a
        ph.append([SIL, t, b - a])
        y = x[int(a * 16000):int(b * 16000)]
        y = y * min(1.0, .9 / (np.abs(y).max() + 1e-6))
        out.append(({"singer": src, "song": song, "lang": "ja", "n": len(y), "ph": [[int(p), round(s, 4), round(e, 4)] for p, s, e in ph], "words": words,
                     "units": [[voc[c] for c in "".join(SUB.get(d, d) for d in m["ipa"]) if c in voc] for m in l], "ipa": " ".join(m["ipa"] for m in l)},
                    np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)))
    return out, bad


def main() -> None:
    jobs = []
    for src, zname in SETS.items():
        if not (R / zname).exists():
            print("missing", zname); continue
        with zipfile.ZipFile(R / zname) as z:
            names = {plain(i): i for i in z.infolist()}
        key = lambda n: pathlib.PurePosixPath(n).stem.lower().removesuffix("_song")
        wav = {key(n): i for n, i in names.items() if n.lower().endswith(".wav") and "speech" not in n.lower()}
        for n, i in names.items():
            if n.lower().endswith(".lab") and key(n) in wav:
                jobs.append((src, zname, wav[key(n)], i, key(n)))
        print(src, len(wav), "recordings, with labels", sum(j[0] == src for j in jobs), flush=True)
    idx, off, bad, use = [], 0, collections.Counter(), collections.Counter()
    with open(PACK / "ja2.part", "wb") as f, ProcessPoolExecutor(8) as pool:
        for out, b in pool.map(load, jobs):
            bad.update(b)
            for e, y in out:
                f.write(y.tobytes()); idx.append(e | {"off": off}); off += len(y)
                for p, s, t in e["ph"]:
                    use[p] += t - s
    (PACK / "ja2.part").replace(PACK / "ja2.i16")
    (PACK / "ja2.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    for s in SETS:
        q = [e for e in idx if e["singer"] == s]
        print(f"{s}: {len({e['song'] for e in q})} tracks {len(q)} phrases {sum(e['n'] for e in q) / 57.6e6:.2f} hours, {sum(len(e['words']) for e in q)} morae")
    print("not used: ", dict(bad)); tot = sum(use.values())
    print("share", " ".join(f"{PHONES[p] if p < 200 else p}:{v / tot:.1%}" for p, v in use.most_common(40)))


if __name__ == "__main__":
    main()
