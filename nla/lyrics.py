"""Reads lyrics, with or without word timings. Timed lyrics become line -> unit, with unit {t text, s start second, e end second}."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

PIECE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’]*|[ぁ-ゖァ-ヺ一-龥㐀-䶵々〆ー]")
JOINED = "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮー"
SMALL_KANA = "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ"


def pieces(text: str) -> list[dict]:
    """Cut a line into the units the app uses: every Chinese character and kana is one unit, small kana and length marks join the previous one, English goes by word."""
    out, end = [], 0
    for m in PIECE.finditer(text):
        if out and m[0] in JOINED and m.start() == end:
            out[-1]["t"] += m[0]
        else:
            if out:
                out[-1]["glue"] = m.start() == end
            out.append({"t": m[0], "glue": False})
        end = m.end()
    return out


def local(name: str) -> str:
    """Drop the namespace and keep the local name of a tag or attribute. TTML exporters spell namespaces differently."""
    return name.rsplit("}", 1)[-1]


def clock(x: str) -> float:
    """"1:02:03.4", "02:03.4" and "3.4s" are all accepted."""
    return sum(float(v) * 60 ** i for i, v in enumerate(reversed(x.strip().rstrip("s").split(":"))))


def sung_spans(e: ET.Element):
    """Word spans of the lead vocal. Backing vocals, translations and romanisations carry a role and are skipped with everything inside them."""
    for c in e:
        if not any(local(k) == "role" for k in c.attrib):
            if local(c.tag) == "span":
                yield c
            yield from sung_spans(c)


def ttml_lines(text: str) -> list[list[dict]]:
    out = []
    for p in ET.fromstring(text).iter():
        if local(p.tag) != "p":
            continue
        line = []
        for sp in sung_spans(p):
            if not sp.get("begin") or not (sp.text or "").strip():
                continue
            u = {"t": sp.text.strip(), "s": clock(sp.get("begin")), "e": clock(sp.get("end"))}
            # when English is split into syllables there is a space between words but not between syllables; remember it so that pronunciations can be looked up per word
            u["glue"] = not ((sp.tail or "").startswith((" ", "\n")) or sp.text.endswith(" "))
            if line and u["t"][0] in SMALL_KANA:          # a small kana forms one sound with the previous kana, and the app counts them as one unit
                line[-1] |= {"t": line[-1]["t"] + u["t"], "e": u["e"], "glue": u["glue"]}
            else:
                line.append(u)
        if line:
            out.append(line)
    return out


def jamendo_lines(d: dict) -> list[list[dict]]:
    out, cur = [], []
    for w in d["words"]:
        cur.append({"t": w["text"], "s": w["start"], "e": w["end"], "glue": False})
        if w["line_end"]:
            out.append(cur)
            cur = []
    return out + ([cur] if cur else [])


YRC_LINE = re.compile(r"^\[(\d+),(\d+)\](.*)$")
YRC_WORD = re.compile(r"\((\d+),(\d+),\d+\)([^(]*)")


def yrc_lines(text: str) -> list[list[dict]]:
    out = []
    for raw in text.splitlines():
        m = YRC_LINE.match(raw)
        if not m:
            continue
        line = [{"t": t.strip(), "s": int(a) / 1000, "e": (int(a) + int(b)) / 1000, "glue": not t.endswith(" ")}
                for a, b, t in YRC_WORD.findall(m[3]) if t.strip()]
        if line:
            out.append(line)
    return out


def even_line(line: list[dict]) -> bool:
    """All units in a line have exactly the same length, so software divided the line evenly and nobody timed it."""
    d = [w["e"] - w["s"] for w in line[:-1]]
    return len(d) >= 3 and max(d) - min(d) < 0.006
