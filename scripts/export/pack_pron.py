"""Pack the Chinese, English and Japanese readings into one file for the phone, and provide the same rules in Python (to check the C++).

  python scripts/export/pack_pron.py <pron_src.json> <sys.dic> export/lyric_pron.bin
Cantonese is appended by scripts/export/yue_table.py join.
Little endian; see write() for the sections. All readings are already ids of the symbols the model outputs.
"""
from __future__ import annotations

import json
import pathlib
import re
import struct
import sys
import zlib

import ja_table

HAN = re.compile("[\u3400-\u9fff々〆ヶ]+")
HA_WORD, HE_WORD = set("じずなるしやらねれげくぐがか"), set("やんこ")      # は and へ before these kana are mostly the start of a word, not particles


def moras(k: str) -> list[str]:
    return re.findall(r".[ァィゥェォャュョヮー]*", k)


class Pron:
    """The same rules as native/lyricalign/neri_lyricalign_pron.cpp. line: [(text, followed by a space)]; returns the symbol ids of every unit."""

    def __init__(self, src: dict, table: ja_table.Table) -> None:
        self.s, self.t = src, table

    def english(self, w: str) -> list[int]:
        w = w.lower().replace("’", "'")
        if w.isdigit():
            return [x for c in w for x in self.s["en"]["zero one two three four five six seven eight nine".split()[int(c)]]]
        b = w.strip("'")
        for q in (w, b, b + "g" if w.endswith(("in'", "in")) else w, w.replace("'", "")):
            if q in self.s["en"]:
                return self.s["en"][q]
        out, w = [], w.replace("'", "")
        while w:
            k, v = next(((k, v) for k, v in self.s["spell"] if w.startswith(k)), (w[0], []))
            out, w = out + v, w[len(k):]
        return out

    def kana(self, text: str) -> list[str]:
        out = []
        for i, c in enumerate(text):
            k = chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c
            p, n = text[i - 1] if i else " ", text[i + 1] if i + 1 < len(text) else " "
            if c == "は" and (HAN.match(p) or n not in HA_WORD):
                k = "ワ"
            if c == "へ" and p != " " and n not in HE_WORD:
                k = "エ"
            out.append(k if k in self.s["kana"] and not HAN.match(c) else "")
        for m in HAN.finditer(text):
            at = m.start()
            for piece, read in self.t.read(m.group(), re.match("[ぁ-ゖ]*", text[m.end():])[0]):
                mm = moras(read)
                for i in range(len(piece)):
                    out[at + i] = "".join(mm[len(mm) * i // len(piece):len(mm) * (i + 1) // len(piece)])
                at += len(piece)
        return out

    def kana_ids(self, k: str) -> list[int]:
        s, out = self.s, []
        for c in k:
            v = s["kana"].get(c, [])
            if c in s["small"] and out:
                if out[-1] in s["vowels"]:
                    out.pop()
                if v[0] == s["j"][0] and out and out[-1] in s["sib"]:
                    v = v[1:]
            out = out + v
        return out

    def line(self, line: list[tuple[str, bool]], lang: str) -> list[list[int]]:
        text, owner = "", []
        for i, (t, space) in enumerate(line):
            t += " " if space else ""
            text += t; owner += [i] * len(t)
        out: list[list[int]] = [[] for _ in line]
        if lang == "ja":
            k = [""] * len(line)
            for c, i in zip(self.kana(text), owner):
                k[i] += c
            out = [self.kana_ids(x) for x in k]
        if lang == "zh":
            for c, i in zip(text, owner):
                out[i] = out[i] + self.s["zh"].get(c, [])
        for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'’]*", text):
            ph = self.english(m.group()); n = m.end() - m.start()
            own = owner[m.start():m.end()]
            idx = sorted(set(own)); cut = [len(ph) * sum(o < i for o in own) // n for i in idx] + [len(ph)]
            for q, i in enumerate(idx):
                out[i] = out[i] + ph[cut[q]:cut[q + 1]]
        return out


def quantize(t: ja_table.Table) -> None:
    """weights are stored in 1 byte in steps of 1/8. Checks use the stored value on both sides."""
    t.e = {k: (r, min(255, max(0, round(w * 8))) / 8) for k, (r, w) in t.e.items()}


def write(src: dict, t: ja_table.Table) -> bytes:
    out = [b"NPR1"]
    u32 = lambda x: out.append(struct.pack("<I", x))
    def blob(b: bytes) -> None:
        u32(len(b)); out.append(b)
    ids = lambda v: bytes([len(v), *v])
    # Chinese: syllable table, then one syllable number for every character from U+3400 to U+9FFF, 0 means none
    syl = {(): 0}
    han = [syl.setdefault(tuple(src["zh"].get(chr(c), ())), len(syl)) for c in range(0x3400, 0xA000)]
    u32(len(syl)); blob(b"".join(ids(v) for v in syl)); out.append(struct.pack(f"<{len(han)}H", *han))
    # English: words sorted by bytes
    ws = sorted(src["en"])
    u32(len(ws)); blob(bytes(len(w) for w in ws)); blob("".join(ws).encode()); blob(bytes(len(src["en"][w]) for w in ws)); blob(bytes(x for w in ws for x in src["en"][w]))
    u32(len(src["spell"])); blob(b"".join(bytes([len(k)]) + k.encode() + ids(v) for k, v in src["spell"]))
    # kana: U+30A0 to U+30FF
    blob(b"".join(ids(src["kana"].get(chr(c), [])) for c in range(0x30A0, 0x3100)))
    blob(bytes(src["vowels"])); blob(bytes(src["j"] + src["sib"]))
    # Japanese runs of kanji: the key is (kanji, following kana); "^" is stored as 0, kana as their low 8 bits
    low = lambda s: bytes(0 if c == "^" else ord(c) & 255 for c in s)
    ks = sorted(t.e, key=lambda k: ([ord(c) for c in k[0]], low(k[1])))
    u32(len(ks)); blob(bytes(len(k[0]) << 4 | len(k[1]) for k in ks)); blob("".join(k[0] for k in ks).encode("utf-16-le")); blob(b"".join(low(k[1]) for k in ks))
    blob(bytes(len(t.e[k][0]) for k in ks)); blob(b"".join(low(t.e[k][0]) for k in ks)); blob(bytes(int(t.e[k][1] * 8) for k in ks))
    return b"".join(out)


def load(src: str, dic: str) -> Pron:
    items = []
    for s, f, cost in ja_table.words(pathlib.Path(dic)):
        if re.fullmatch(f"[{ja_table.HAN}ぁ-ゖァ-ヺー]+", s) and (p := ja_table.split(s, f[17])) and all(all("ァ" <= c <= "ー" for c in x[2]) for x in p):
            items.append((s, p, f, cost))
    t = ja_table.build(items, 32767); quantize(t)
    return Pron(json.loads(pathlib.Path(src).read_text(encoding="utf-8")), t)


if __name__ == "__main__":
    p = load(sys.argv[1], sys.argv[2])
    b = write(p.s, p.t)
    o = pathlib.Path(sys.argv[3]); o.parent.mkdir(exist_ok=True); o.write_bytes(b)
    print(f"{o.name}: {len(b) / 1e6:.2f} MB, compressed {len(zlib.compress(b, 9)) / 1e6:.2f} MB; Chinese {len(p.s['zh'])} characters, English {len(p.s['en'])} words, Japanese {len(p.t.e)} entries")
