"""Write data/testset.json: the 20 English songs of JamendoLyrics with manual word times. Evaluation only, never training.

  python scripts/data/get_hf.py datasets/jamendolyrics/jamendolyrics data/jamendo --path subsets/en
  python scripts/data/make_testset.py
Every song: {id, lang, audio, vocals, limit, split, lines: [[{t, s, e}, ...], ...]}, times in seconds; limit is the length of the audio, lines after it are dropped.
vocals is where separated vocals are expected (data/vocals/<id>.vocals.flac, see docs/data.md); only a few of the comparisons need them.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import soundfile as sf

from nla.lyrics import jamendo_lines
from nla.paths import DATA

FOLDER = "jamendo/subsets/en"

out = []
for l in (DATA / FOLDER / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
    d = json.loads(l)
    out.append({"id": "jam_" + pathlib.Path(d["file_name"]).stem, "lang": "en", "audio": f"{FOLDER}/{d['file_name']}", "lines": jamendo_lines(d)})
# Rules and thresholds are only tuned on dev; final results only use test. The split was fixed before any model had a score: the first 6 songs by the hash of their id are dev
dev = sorted((s["id"] for s in out), key=lambda i: hashlib.sha1(i.encode()).hexdigest())[:6]
for s in out:
    i = sf.info(str(DATA / s["audio"]))
    s["limit"] = round(i.frames / i.samplerate, 3)
    n = len(s["lines"])
    s["lines"] = [x for x in s["lines"] if x and x[-1]["e"] <= s["limit"] + 0.5]
    s["split"] = "dev" if s["id"] in dev else "test"
    s["vocals"] = f"vocals/{s['id']}.vocals.flac"
    print(s["split"], s["id"], f"{s['limit']:.0f} s", f"{len(s['lines'])}/{n} lines", sum(map(len, s["lines"])), "words")
(DATA / "testset.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
