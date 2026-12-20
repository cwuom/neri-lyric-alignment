"""Cantonese readings for the phone: one default reading per character, plus the words in which the reading changes; the lookup goes left to right and takes the longest word.

  python scripts/export/yue_table.py build/yue.json       # needs ToJyutping; also checks the result on example sentences
  python scripts/export/yue_table.py join export/lyric_pron.bin build/yue.json export/nla-pron.bin    # append to the table made by pack_pron.py; older apps ignore the addition
  python scripts/export/yue_table.py check export/nla-pron.bin build/yue.json       # compare the C++ lookup with the rules here
Character readings come from ToJyutping (BSD-2), words from rime-cantonese (CC BY 4.0). Tones do not matter to the model and readings with the same spelling need no distinction, so very few words have to be stored.
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import struct
import sys

from nla.g2p import jyutping_ipa
from nla.paths import RAW

LONGEST = 4
HAN = [chr(c) for c in range(0x3400, 0xA000)]


def lookup(text: str, chars: dict[str, str], words: dict[str, list[str]]) -> list[str]:
    """The same rules as the native code."""
    out, i = [], 0
    while i < len(text):
        n = next((n for n in range(min(LONGEST, len(text) - i), 1, -1) if text[i:i + n] in words), 0)
        out += words[text[i:i + n]] if n else [chars.get(text[i], "")]
        i += n or 1
    return out


def build() -> tuple[dict[str, str], dict[str, list[str]]]:
    import ToJyutping
    chars = {}
    for c in HAN:
        if (p := ToJyutping.get_jyutping_list(c)[0][1]) and (s := jyutping_ipa(p.split()[0])):
            chars[c] = s
    words: dict[str, list[str]] = {}
    rows = collections.defaultdict(list)
    for l in (RAW / "rime/jyut6ping3.words.dict.yaml").read_text(encoding="utf-8").split("\n...\n")[-1].splitlines():
        q = l.split("\t")
        if len(q) >= 2 and 2 <= len(q[0]) <= LONGEST and all("\u3400" <= c <= "\u9fff" for c in q[0]) and len(p := q[1].split()) == len(q[0]):
            rows[len(q[0])].append((q[0], [jyutping_ipa(x) for x in p]))
    for n in sorted(rows):                                              # short words first; longer ones only when the shorter ones do not produce them
        seen = {}
        for w, s in rows[n]:
            seen.setdefault(w, s)                                       # take the first reading of a word that has several
        new = {w: s for w, s in seen.items() if all(s) and lookup(w, chars, words) != s}
        words |= new
        print(f"{n}-character words {len(seen)}, to store {len(new)}", flush=True)
    return chars, words


def section(yue: dict) -> bytes:
    """The Cantonese section: syllable table, default reading of every character, words in which the reading changes."""
    from nla.zipa import vocab
    voc = vocab()
    u32, ids = lambda x: struct.pack("<I", x), lambda s: tuple(voc[c] for c in s)
    syl = {(): 0}
    han = [syl.setdefault(ids(yue["chars"].get(c, "")), len(syl)) for c in HAN]
    words = sorted(yue["words"].items(), key=lambda x: [ord(c) for c in x[0]])
    read = [syl.setdefault(ids(s), len(syl)) for _, w in words for s in w]
    blob = lambda b: u32(len(b)) + b
    return b"".join([b"YUE1", u32(len(syl)), blob(b"".join(bytes([len(v), *v]) for v in syl)), struct.pack(f"<{len(han)}H", *han),
                     blob(bytes(len(w) for w, _ in words)), blob("".join(w for w, _ in words).encode("utf-16-le")), blob(struct.pack(f"<{len(read)}H", *read))])


def check(table: str, src: str) -> None:
    import random

    import numpy as np

    from nla import app
    from nla.zipa import vocab
    voc, yue = vocab(), json.loads(pathlib.Path(src).read_text(encoding="utf-8"))
    blob = pathlib.Path(table).read_bytes(); data, old = (np.frombuffer(b, np.uint8) for b in (blob, blob.rsplit(b"YUE1", 1)[0]))
    native = lambda t, text, lang: {a: s for a, _, s in app.pronounce(t, text, lang)}              # position -> symbols; characters without a reading are left out
    r, words = random.Random(3), list(yue["words"])
    texts = ["".join(r.choice(words) if r.random() < .5 else r.choice(list(yue["chars"])) for _ in range(r.randint(1, 8))) for _ in range(3000)]
    want = lambda t: {i: [voc[c] for c in s] for i, s in enumerate(lookup(t, yue["chars"], yue["words"])) if s}
    bad = sum(native(data, t, "yue") != want(t) for t in texts)
    same = sum(native(data, t, l) != native(old, t, l) for t in texts[:400] + ["海阔天空 oh baby", "君の名は 今日", "Rock'n roll 24"] for l in ("zh", "en", "ja"))
    print(f"random: {len(texts)} sentences, Cantonese differing from the rules here {bad}; after adding Cantonese, changes in the other three languages {same}; reading Cantonese with a table that has none: {native(old, '海阔天空', 'yue')}")


if __name__ == "__main__":
    if sys.argv[1] == "join":
        base = pathlib.Path(sys.argv[2]).read_bytes(); add = section(json.loads(pathlib.Path(sys.argv[3]).read_text(encoding="utf-8")))
        pathlib.Path(sys.argv[4]).write_bytes(base + add); print(f"{len(base)} + {len(add)} bytes"); sys.exit()
    if sys.argv[1] == "check":
        check(*sys.argv[2:4]); sys.exit()
    import ToJyutping
    chars, words = build()
    out = pathlib.Path(sys.argv[1]); out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps({"chars": chars, "words": words}, ensure_ascii=False), encoding="utf-8")
    print(len(chars), "characters", len(words), "words, readings", len(set(chars.values()) | {s for w in words.values() for s in w}), "kinds")
    same = total = 0; wrong = collections.Counter()
    with open(RAW / "cv_yue/validated_sentences.tsv", encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            t = "".join(c if "\u3400" <= c <= "\u9fff" else " " for c in d["sentence"])
            for run in t.split():
                ref = [jyutping_ipa((p or "").split()[0]) if p else "" for _, p in ToJyutping.get_jyutping_list(run)]
                for c, a, b in zip(run, lookup(run, chars, words), ref):
                    total += 1; same += a == b; wrong[c, a, b] += a != b
    print(f"example sentences: {total} characters, agreeing with ToJyutping {same / total:.2%}"); print(wrong.most_common(24))
