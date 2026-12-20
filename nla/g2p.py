"""Lyrics to IPA (ZIPA's single-character symbols). Takes the units of a line, returns a list of phones per unit.

Used on a computer for evaluation and for making data. The phone uses a lookup table instead.
"""
from __future__ import annotations

import functools
import re
import unicodedata

from .phones import cut as cut_ids
from .phones import en_label, zh_syllable

ARPA = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð",
        "EH": "ɛ", "ER": "ɝ", "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i", "JH": "dʒ", "K": "k", "L": "l",
        "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ",
        "UH": "ʊ", "UW": "u", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}
INIT = {"b": "p", "p": "pʰ", "m": "m", "f": "f", "d": "t", "t": "tʰ", "n": "n", "l": "l", "g": "k", "k": "kʰ", "h": "x", "j": "tɕ",
        "q": "tɕʰ", "x": "ɕ", "zh": "ʈʂ", "ch": "ʈʂʰ", "sh": "ʂ", "r": "ɻ", "z": "ts", "c": "tsʰ", "s": "s", "": ""}
FINAL = {"a": "a", "o": "wo", "e": "ɤ", "ai": "ai", "ei": "ei", "ao": "au", "ou": "ou", "an": "an", "en": "ən", "ang": "aŋ", "eng": "əŋ",
         "ong": "ʊŋ", "i": "i", "ia": "ja", "ie": "je", "iao": "jau", "iu": "jou", "ian": "jɛn", "in": "in", "iang": "jaŋ", "ing": "iŋ",
         "iong": "jʊŋ", "u": "u", "ua": "wa", "uo": "wo", "uai": "wai", "ui": "wei", "uan": "wan", "un": "wən", "uang": "waŋ",
         "ueng": "wəŋ", "v": "y", "ve": "ɥe", "van": "ɥɛn", "vn": "yn", "er": "aɻ", "ê": "e", "io": "jo"}
KANA = {"ア": "a", "イ": "i", "ウ": "ɯ", "エ": "e", "オ": "o", "カ": "ka", "キ": "ki", "ク": "kɯ", "ケ": "ke", "コ": "ko", "サ": "sa", "シ": "ɕi",
        "ス": "sɯ", "セ": "se", "ソ": "so", "タ": "ta", "チ": "tɕi", "ツ": "tsɯ", "テ": "te", "ト": "to", "ナ": "na", "ニ": "ɲi", "ヌ": "nɯ",
        "ネ": "ne", "ノ": "no", "ハ": "ha", "ヒ": "çi", "フ": "ɸɯ", "ヘ": "he", "ホ": "ho", "マ": "ma", "ミ": "mi", "ム": "mɯ", "メ": "me",
        "モ": "mo", "ヤ": "ja", "ユ": "jɯ", "ヨ": "jo", "ラ": "ɾa", "リ": "ɾi", "ル": "ɾɯ", "レ": "ɾe", "ロ": "ɾo", "ワ": "wa", "ヲ": "o",
        "ン": "ɴ", "ガ": "ɡa", "ギ": "ɡi", "グ": "ɡɯ", "ゲ": "ɡe", "ゴ": "ɡo", "ザ": "za", "ジ": "dʑi", "ズ": "zɯ", "ゼ": "ze", "ゾ": "zo",
        "ダ": "da", "ヂ": "dʑi", "ヅ": "zɯ", "デ": "de", "ド": "do", "バ": "ba", "ビ": "bi", "ブ": "bɯ", "ベ": "be", "ボ": "bo", "パ": "pa",
        "ピ": "pi", "プ": "pɯ", "ペ": "pe", "ポ": "po", "ヴ": "bɯ", "ッ": "", "ー": "ː", "ァ": "a", "ィ": "i", "ゥ": "ɯ", "ェ": "e", "ォ": "o",
        "ャ": "ja", "ュ": "jɯ", "ョ": "jo", "ヮ": "wa"}
SMALL = "ァィゥェォャュョヮ"
DIGIT_EN = "zero one two three four five six seven eight nine".split()


@functools.lru_cache(None)
def _cmu():
    import cmudict
    return cmudict.dict()


# English words missing from the dictionary are guessed from letter groups, longest match first
SPELL = [("tion", "ʃən"), ("igh", "aɪ"), ("sh", "ʃ"), ("ch", "tʃ"), ("th", "θ"), ("ph", "f"), ("ng", "ŋ"), ("ck", "k"), ("qu", "kw"),
         ("oo", "u"), ("ee", "i"), ("ea", "i"), ("ai", "eɪ"), ("ay", "eɪ"), ("ou", "aʊ"), ("ow", "oʊ"), ("oi", "ɔɪ"), ("a", "æ"), ("b", "b"),
         ("c", "k"), ("d", "d"), ("e", "ɛ"), ("f", "f"), ("g", "ɡ"), ("h", "h"), ("i", "ɪ"), ("j", "dʒ"), ("k", "k"), ("l", "l"), ("m", "m"),
         ("n", "n"), ("o", "oʊ"), ("p", "p"), ("q", "k"), ("r", "ɹ"), ("s", "s"), ("t", "t"), ("u", "ʌ"), ("v", "v"), ("w", "w"), ("x", "ks"),
         ("y", "i"), ("z", "z")]


@functools.lru_cache(None)
def english(word: str) -> str:
    w = re.sub(r"[^a-z0-9']", "", unicodedata.normalize("NFKC", word).lower().replace("’", "'"))
    if w.isdigit():
        return "".join(english(DIGIT_EN[int(c)]) for c in w)
    d = _cmu()
    for q in (w, w.strip("'"), w.strip("'") + "g" if w.endswith(("in'", "in")) else w, w.replace("'", "")):
        if d.get(q):
            return "".join(ARPA[p.rstrip("012")] for p in d[q][0])
    out, w = "", w.replace("'", "")
    while w:
        k, v = next(((k, v) for k, v in SPELL if w.startswith(k)), (w[0], ""))
        out, w = out + v, w[len(k):]
    return out


def pinyin_ipa(py: str) -> str:
    py = py.replace("ü", "v")
    if py in ("m", "n", "ng", "hm", "hng"):
        return {"m": "m", "n": "n", "ng": "ŋ"}.get(py, "m")
    py = re.sub(r"^yu", "v", py) if py.startswith("yu") else re.sub(r"^y(?=i)", "", py)
    py = re.sub(r"^y", "i", py)
    py = re.sub(r"^wu", "u", py)
    py = re.sub(r"^w", "u", py)
    py = {"uei": "ui", "uen": "un", "iou": "iu", "vong": "iong"}.get(py, py)
    i = next((x for x in ("zh", "ch", "sh", *"bpmfdtnlgkhjqxrzcs") if py.startswith(x)), "")
    f = py[len(i):]
    if i in ("j", "q", "x") and f.startswith("u"):
        f = "v" + f[1:]
    if i in ("zh", "ch", "sh", "r") and f == "i":
        return INIT[i] + "ɻ"
    if i in ("z", "c", "s") and f == "i":
        return INIT[i] + "ɨ"
    if i in ("b", "p", "m", "f") and f == "o":
        f = "uo"
    return INIT[i] + FINAL.get(f, f)


def kana_ipa(k: str) -> str:
    out = ""
    for c in k:
        if c in SMALL and out:
            v = KANA[c]
            out = re.sub(r"[aiɯeo]$", "", out)
            out += v[1:] if v[0] == "j" and out[-1:] in ("ɕ", "ʑ") else v
        else:
            out += KANA.get(c, "")
    return out


def is_han(c: str) -> bool:
    return "\u3400" <= c <= "\u9fff" or c in "々〆ヶ"


def to_kata(s: str) -> str:
    return "".join(chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c for c in s)


@functools.lru_cache(None)
def _tagger():
    import fugashi
    return fugashi.Tagger()


def moras(k: str) -> list[str]:
    return re.findall(r".[ァィゥェォャュョヮー]*", k)


def ja_chars(text: str) -> list[str]:
    """Give every Japanese character a piece of katakana reading. When a run of kanji shares one reading it is divided evenly by morae, so positions other than the start of the word are approximate."""
    out = [""] * len(text)
    k = 0
    for w in _tagger()(text):
        s = text.find(w.surface, k)
        if s < 0:
            continue
        k = s + len(w.surface)
        kata = to_kata(w.surface)
        read = getattr(w.feature, "kana", None) or kata
        if w.surface in ("は", "へ") and getattr(w.feature, "pos1", "") == "助詞":
            read = {"は": "ワ", "へ": "エ"}[w.surface]
        if not any(is_han(c) for c in w.surface):
            for j, c in enumerate(kata if len(w.surface) > 1 or not read or len(read) > 1 else read):
                out[s + j] = c if c in KANA else ""
            continue
        pat = "".join("(.+?)" if g[0] else re.escape(g[1]) for g in
                      [(is_han(q[0]), q) for q in re.findall(r"[\u3400-\u9fff々〆ヶ]+|[^\u3400-\u9fff々〆ヶ]+", kata)])
        m = re.fullmatch(pat, read)
        gi, j = 1, 0
        for q in re.findall(r"[\u3400-\u9fff々〆ヶ]+|[^\u3400-\u9fff々〆ヶ]+", kata):
            if is_han(q[0]):
                mm = moras(m[gi] if m else (read if j == 0 else ""))
                gi += 1
                for i in range(len(q)):
                    out[s + j + i] = "".join(mm[len(mm) * i // len(q):len(mm) * (i + 1) // len(q)])
            else:
                for i, c in enumerate(q):
                    out[s + j + i] = c if c in KANA else ""
            j += len(q)
    return out


def line_phones(line: list[dict], lang: str) -> list[list[str]]:
    """Phones of every unit in a line (lists of single characters). May contain empty ones (punctuation only)."""
    text, owner = "", []
    for i, u in enumerate(line):
        t = u["t"] + ("" if u["glue"] else " ")
        text += t
        owner += [i] * len(t)
    out: list[str] = [""] * len(line)
    if lang == "ja":
        kana = ja_chars(text)
        for c, i in zip(kana, owner):
            out[i] += c
        # a small kana or length mark may end up in the next unit, so convert by reading first and join afterwards
        out = [kana_ipa(x) for x in out]
    if lang == "zh":
        from pypinyin import Style, pinyin
        runs = [(m.start(), m.group()) for m in re.finditer(r"[\u3400-\u9fff]+", text)]
        for s, r in runs:
            for j, p in enumerate(pinyin(r, style=Style.NORMAL, errors=lambda x: [""] * len(x), neutral_tone_with_five=False)):
                out[owner[s + j]] += pinyin_ipa(p[0])
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'’]*", text):     # English words, which can appear in all three languages
        ph = english(m.group())
        idx = sorted(set(owner[m.start():m.end()]))
        cut = [len(ph) * sum(owner[c] < i for c in range(m.start(), m.end())) // len(m.group()) for i in idx] + [len(ph)]
        for q, i in enumerate(idx):
            out[i] += ph[cut[q]:cut[q + 1]]
    return [list(x) for x in out]


_LOOSE = str.maketrans({"ʌ": "ə", "ɑ": "a", "p": "pʰ", "t": "tʰ", "k": "kʰ", "ɲ": "n"})


@functools.lru_cache(None)
def english_ids(word: str) -> tuple[int, ...]:
    """Ids of an English word in the shared phone inventory."""
    w = re.sub(r"[^a-z0-9']", "", unicodedata.normalize("NFKC", word).lower().replace("’", "'"))
    if w.isdigit():
        return tuple(x for c in w for x in english_ids(DIGIT_EN[int(c)]))
    d = _cmu()
    for q in (w, w.strip("'"), w.strip("'") + "g" if w.endswith(("in'", "in")) else w, w.replace("'", "")):
        if d.get(q):
            return tuple(x for p in d[q][0] for x in en_label(p))
    return tuple(cut_ids(english(word).replace("tʃ", "\0").translate(_LOOSE).replace("\0", "tʃ")))


def line_ids(line: list[dict], lang: str) -> list[list[int]]:
    """Ids of every unit of a line in the shared phone inventory, for aligning with our own model."""
    text, owner = "", []
    for i, u in enumerate(line):
        t = u["t"] + ("" if u["glue"] else " ")
        text += t
        owner += [i] * len(t)
    out: list[list[int]] = [[] for _ in line]
    if lang == "ja":
        kana = [""] * len(line)
        for c, i in zip(ja_chars(text), owner):
            kana[i] += c
        out = [cut_ids(kana_ipa(k).replace("ɲ", "n")) for k in kana]
    if lang == "zh":
        from pypinyin import Style, pinyin
        for m in re.finditer(r"[\u3400-\u9fff]+", text):
            for j, p in enumerate(pinyin(m.group(), style=Style.NORMAL, errors=lambda x: [""] * len(x))):
                out[owner[m.start() + j]] += zh_syllable(p[0]) if p[0] else []
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'’]*", text):
        ph = english_ids(m.group())
        idx = sorted(set(owner[m.start():m.end()]))
        at = [len(ph) * sum(owner[c] < i for c in range(m.start(), m.end())) // len(m.group()) for i in idx] + [len(ph)]
        for q, i in enumerate(idx):
            out[i] += ph[at[q]:at[q + 1]]
    return out


# Jyutping. Written with the symbols ZIPA really outputs, not the most accurate IPA: it never uses ɐ, ɵ or the unreleased p̚ t̚ k̚,
# and writing them would mean aligning against symbols the model never says. The spelling was chosen by how well it separates the right text from the wrong text (E49)
YUE_INIT = {"b": "p", "p": "pʰ", "m": "m", "f": "f", "d": "t", "t": "tʰ", "n": "n", "l": "l", "gw": "kw", "kw": "kʰw", "g": "k", "k": "kʰ",
            "ng": "ŋ", "h": "h", "w": "w", "z": "tʃ", "c": "tʃʰ", "s": "s", "j": "j", "": ""}
YUE_VOWEL = {"aa": "a", "a": "a", "e": "ɛ", "i": "i", "o": "ɔ", "u": "u", "oe": "œ", "eo": "o", "yu": "y"}
YUE_CODA = {"": "", "i": "j", "u": "u", "m": "m", "n": "n", "ng": "ŋ", "p": "p", "t": "t", "k": "k"}
YUE_WHOLE = {"ei": "ej", "ou": "ou", "ing": "iŋ", "ik": "ik", "ung": "ʊŋ", "uk": "ʊk", "eoi": "oj"}      # the few vowels that change with the following sound
_YUE = re.compile("(gw|kw|ng|[bpmfdtnlgkhwzcsj]?)(aa|yu|oe|eo|[aeiou])(ng|[iumnptk]?)")


def jyutping_ipa(jp: str) -> str:
    """"gwong2" -> "kwɔŋ". Returns an empty string when unknown."""
    s = re.sub(r"\d", "", jp.lower())
    if s in ("m", "hm"):
        return "m"
    if s in ("ng", "hng"):
        return "ŋ"
    m = _YUE.fullmatch(s)
    if not m:
        return ""
    i, v, c = m.groups()
    return YUE_INIT[i] + YUE_WHOLE.get(v + c, YUE_VOWEL[v] + YUE_CODA[c])
