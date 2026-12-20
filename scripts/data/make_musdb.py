"""Turn the lyric annotations of MUSDB18 into an evaluation set and a training list: data/musdb_test.json and data/musdb_train.json. The audio is read where it is (NLA_MUSDB), not copied.

  python scripts/data/make_musdb.py <annotation folder>
The folder needs word/*_align.csv (word onsets, Zenodo 15547046, MIT), x/*.txt (lyrics by section, Zenodo 3989267, CC BY-NC-SA 4.0) and tracklist.csv (genres).
Lines of the test set follow the sections: a word belongs to the latest section that starts before it. Section times are whole seconds, so they only split lines and are never used as truth.
The training list only keeps sections sung by one person or by several people singing the same words (a, b); sections where people sing different words at once (c) are left out.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys

from nla.paths import DATA
sec = lambda t: sum(float(x) * 60 ** k for k, x in enumerate(reversed(t.split(":"))))


def sections(p: pathlib.Path) -> list[tuple[float, float, str, str]]:
    """Every section as (start, end, kind, lyrics)."""
    out = []
    for l in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if m := re.match(r"\s*(\d+:\d+(?:\.\d+)?)\s+(\d+:\d+(?:\.\d+)?)\s+(\*?\s*[abcd]\*?)\s*(.*)", l):
            out.append((sec(m[1]), sec(m[2]), m[3].replace(" ", ""), m[4].strip()))
    return out


def main() -> None:
    root = pathlib.Path(sys.argv[1])
    with open(root / "tracklist.csv", encoding="utf-8") as f:
        genre = {x["Track Name"]: x["Genre"] for x in csv.DictReader(f)}
    words = {p.name.removesuffix("_align.csv").replace("_", "'"): p for p in (root / "word").glob("*.csv")}
    test, train = [], []
    for name, p in sorted(words.items()):
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:                        # one file was saved on a Chinese system, its apostrophes are GBK
            text = raw.decode("gb18030")
        w = [(float(a), b.strip().replace("’", "'")) for a, b, *_ in csv.reader(text.splitlines()) if b.strip()]
        cut = [s[0] for s in sections(root / "x" / f"{name}.txt") if not s[2].endswith("d")]
        lines: dict[int, list] = {}
        for t, x in w:
            lines.setdefault(max(0, sum(c <= t + .2 for c in cut) - 1), []).append({"t": x, "s": t, "glue": False})
        back = sum(b[0] < a[0] for a, b in zip(w, w[1:]))
        test.append({"id": name, "genre": genre[name], "lang": "en", "lines": [lines[k] for k in sorted(lines)]})
        print(f"{genre[name]:12s} {name[:45]:45s} {len(w):4d} words {len(lines):3d} lines" + (f", {back} places where time runs backwards" if back else ""))
    for p in sorted((root / "x").glob("*.txt")):
        if p.stem not in words and p.stem in genre:
            q = [s for s in sections(p) if s[2] in ("a", "b") and s[3]]
            train.append({"id": p.stem, "genre": genre[p.stem], "sections": q})
    print(len(test), "test songs", len(train), "training songs", sum(len(s["sections"]) for s in train), "segments", round(sum(b - a for s in train for a, b, *_ in s["sections"]) / 3600, 2), "hours")
    for n, d in (("test", test), ("train", train)):
        (DATA / f"musdb_{n}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
