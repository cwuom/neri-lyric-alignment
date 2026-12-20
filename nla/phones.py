"""One phone inventory for Chinese, English and Japanese. Every source is first written as an IPA string and then cut into these symbols, so training labels and lyrics take the same route."""
from __future__ import annotations

import re

SIL = 0
PHONES = ["<sil>",
          "a", "æ", "ə", "ɔ", "ɛ", "e", "i", "ɪ", "o", "u", "ʊ", "ɯ", "y", "ɤ", "ɨ", "ɝ",
          "p", "pʰ", "b", "t", "tʰ", "d", "k", "kʰ", "ɡ",
          "ts", "tsʰ", "tɕ", "tɕʰ", "dʑ", "ʈʂ", "ʈʂʰ", "tʃ", "dʒ",
          "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "ɕ", "ʂ", "x", "h", "ç", "ɸ",
          "m", "n", "ŋ", "ɴ", "l", "ɹ", "ɻ", "ɾ", "w", "j", "ɥ"]
ID = {p: i for i, p in enumerate(PHONES)}
_RE = re.compile("|".join(sorted(map(re.escape, PHONES[1:]), key=len, reverse=True)))
VOWELS = {ID[p] for p in "a æ ə ɔ ɛ e i ɪ o u ʊ ɯ y ɤ ɨ ɝ".split()}
GLIDES = {ID[p] for p in "w j ɥ".split()}

EN = {"AA": "a", "AE": "æ", "AH": "ə", "AO": "ɔ", "AW": "au", "AY": "ai", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɝ",
      "EY": "ei", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i", "JH": "dʒ", "K": "kʰ", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
      "OW": "ou", "OY": "ɔi", "P": "pʰ", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "tʰ", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
      "Y": "j", "Z": "z", "ZH": "ʒ"}
ZH_INIT = {"b": "p", "p": "pʰ", "m": "m", "f": "f", "d": "t", "t": "tʰ", "n": "n", "l": "l", "g": "k", "k": "kʰ", "h": "x", "j": "tɕ",
           "q": "tɕʰ", "x": "ɕ", "zh": "ʈʂ", "ch": "ʈʂʰ", "sh": "ʂ", "r": "ɻ", "z": "ts", "c": "tsʰ", "s": "s"}
ZH_FINAL = {"a": "a", "o": "o", "e": "ɤ", "ai": "ai", "ei": "ei", "ao": "au", "ou": "ou", "an": "an", "en": "ən", "ang": "aŋ", "eng": "əŋ",
            "ong": "ʊŋ", "i": "i", "ia": "ja", "ie": "jɛ", "iao": "jau", "iou": "jou", "ian": "jɛn", "in": "in", "iang": "jaŋ", "ing": "iŋ",
            "iong": "jʊŋ", "u": "u", "ua": "wa", "uo": "wo", "uai": "wai", "uei": "wei", "uan": "wan", "uen": "wən", "uang": "waŋ",
            "ueng": "wəŋ", "v": "y", "ve": "ɥɛ", "van": "ɥɛn", "vn": "yn", "er": "aɻ", "io": "jo", "ê": "ɛ"}


def cut(ipa: str) -> list[int]:
    """Cut an IPA string into ids, merging repeated neighbours."""
    out: list[int] = []
    for m in _RE.findall(ipa):
        if not out or out[-1] != ID[m]:
            out.append(ID[m])
    return out


def en_label(p: str) -> list[int]:
    return cut(EN[p.rstrip("012")])


def zh_label(p: str, prev: str = "") -> list[int]:
    """A pinyin initial or final (finals fully spelled out: iou, uei, uen, v). prev is the preceding initial and decides how i is read."""
    if p in ZH_INIT:
        return cut(ZH_INIT[p])
    if p == "i" and prev in ("zh", "ch", "sh", "r"):
        return cut("ɻ")
    if p == "i" and prev in ("z", "c", "s"):
        return cut("ɨ")
    return cut(ZH_FINAL[p])


JA = {"c": "k", "ɟ": "ɡ", "ɲ": "n", "ɰ̃": "ɴ", "ʑ": "dʑ", "dz": "z", "ɨ": "ɯ", "ʔ": ""}


def ja_label(p: str, nxt: str = "") -> list[int]:
    """GTSinger's Japanese uses MFA phones: length mark ː, devoicing ̥ , palatalisation ʲ (a glide unless i follows)."""
    base = p.replace("ː", "").replace("\u0325", "").replace("ʲ", "")
    y = ("ʲ" in p or base in ("c", "ɟ", "ɲ")) and nxt.replace("\u0325", "").rstrip("ː") != "i"
    return cut(JA.get(base, base) + ("j" if y else ""))


def pinyin_parts(py: str) -> tuple[str, str]:
    """"zhuang" -> ("zh", "uang"); y and w of a zero initial are restored to the fully spelled final."""
    py = py.replace("ü", "v")
    if py.startswith("yu"):
        py = "v" + py[2:] if py != "yong" else py
        py = {"vn": "vn", "van": "van", "ve": "ve"}.get(py, py)
    elif py.startswith("y"):
        py = py[1:] if py[1:2] == "i" else "i" + py[1:]
    elif py.startswith("w"):
        py = py[1:] if py[1:2] == "u" else "u" + py[1:]
    i = next((x for x in ("zh", "ch", "sh", *"bpmfdtnlgkhjqxrzcs") if py.startswith(x)), "")
    f = py[len(i):]
    if i in ("j", "q", "x") and f.startswith("u"):
        f = "v" + f[1:]
    f = {"iu": "iou", "ui": "uei", "un": "uen", "you": "iou"}.get(f, f)
    return i, f


def zh_syllable(py: str) -> list[int]:
    if py in ("m", "hm", "n", "ng", "hng"):
        return cut("m" if "m" in py else "n" if py == "n" else "ŋ")
    i, f = pinyin_parts(py)
    out = (zh_label(i) if i else []) + (zh_label(f, i) if f in ZH_FINAL else [])
    return [x for k, x in enumerate(out) if k == 0 or out[k - 1] != x]


def spread(ids: list[int], start: float, dur: float) -> list[tuple[int, float, float]]:
    """Share out the time when one label covers several phones: glides and codas are short, the main vowel takes the rest."""
    if len(ids) == 1:
        return [(ids[0], start, start + dur)]
    core = next((k for k, p in enumerate(ids) if p in VOWELS), len(ids) - 1)
    d = [0.0] * len(ids)
    for k in range(len(ids)):
        if k < core:
            d[k] = min(.08, .2 * dur)
        elif k > core:
            d[k] = min(.18, .3 * dur)
    d[core] = dur - sum(d)
    out, t = [], start
    for p, x in zip(ids, d):
        out.append((p, t, t + x)); t += x
    return out
