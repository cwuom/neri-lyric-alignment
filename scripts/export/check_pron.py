"""Compare the C++ lookup in the pronunciation table with the Python reference, over the cases of dump_pron.py, lyrics, and random text.

  python scripts/export/check_pron.py pron_src.json sys.dic lines.json         # lines.json: [{"text": ...}, ...]
"""
import ctypes
import json
import pathlib
import sys

import numpy as np

from nla import app
from pack_pron import load, write

p = load(sys.argv[1], sys.argv[2])
data, buf, C, ptr = np.frombuffer(write(p.s, p.t), np.uint8), np.zeros(1 << 16, np.int32), app.library(), app._ptr


def read(line: list[tuple[str, bool]], lang: str) -> list[list[int]]:
    text = "".join(x + " " * bool(s) for x, s in line); raw = text.encode("utf-16-le")
    ends = app._ints(np.cumsum([len((x + " " * bool(s)).encode("utf-16-le")) // 2 for x, s in line]))
    n = C.app_pron(ptr(data), ctypes.c_size_t(len(data)), raw, len(raw) // 2, ptr(ends), len(ends), app.LANGUAGES[lang], ptr(buf))
    assert n >= 0
    out, i = [], 0
    while i < n:
        out.append(buf[i + 1:i + 1 + buf[i]].tolist()); i += 1 + int(buf[i])
    return out


cases = [([(u["t"], not u["glue"]) for u in c["line"]], c["lang"]) for c in p.s["cases"]]
r = np.random.default_rng(0)
han, kana = list(p.s["zh"]), list(p.s["kana"]) + [chr(c) for c in range(0x3041, 0x3097)]
lines = [x["text"] for x in json.loads(pathlib.Path(sys.argv[3]).read_text(encoding="utf-8"))]
lines += ["".join(r.choice(han if r.random() < .5 else kana) for _ in range(int(r.integers(1, 25)))) for _ in range(2000)]
lines += ["ャア", "ー", "々", "漢", "君はI love you、3回", "ッ", "シャァ"]
for t in lines:
    i, line = 0, []
    while i < len(t):
        k = int(r.integers(1, 4)); line.append((t[i:i + k], bool(r.random() < .1))); i += k
    cases.append((line, "ja"))
bad = [(a, b) for a, b in cases if read(a, b) != p.line(a, b)]
print(f"readings of {len(cases)} lines, different {len(bad)}", bad[:3])
sys.exit(bool(bad))
