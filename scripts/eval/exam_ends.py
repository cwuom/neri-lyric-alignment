"""Store the frame probabilities of both outputs and the labelled start and end of every unit, for studying when a unit stops being sung.

  python scripts/eval/exam_ends.py runs/t8/last.pt exams/t8/ends_dev
  python scripts/eval/exam_ends.py runs/t8/last.pt exams/t8/ends --fresh

The aligner uses the output that hears pronunciations (lp). The other one was trained on the phone times of GTSinger and M4Singer, so it knows which phone is being sung at any moment
or that nobody is singing (column 0 of ph). Songs are chosen exactly as in exam.py; --fresh is the set never used for tuning.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

import eval_val
from nla.listen import load_audio, load_model, posterior
from nla.model import Mel
from nla.paths import DATA
from nla.phones import PHONES
from nla.zipa import SUB, line_units, vocab

fresh = "--fresh" in sys.argv
out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
dev = "cuda"
model, _ = load_model(sys.argv[1], dev)
mel, voc, rec = Mel().to(dev), vocab(), []


def put(x: np.ndarray, r: dict) -> None:
    np.savez(out / f"{len(rec):03d}.npz", lp=posterior(model, mel, x, dev, "ctc").astype(np.float16),
             ph=posterior(model, mel, x, dev, "hmm").astype(np.float16))
    rec.append(r)


def times(lines: list, key: str) -> list:
    return [[round(float(u[key]), 4) for u in l] for l in lines]


for s in json.loads((DATA / "testset.json").read_text(encoding="utf-8")):
    if s["split"] != ("test" if fresh else "dev"):
        continue
    put(load_audio(DATA / s["audio"]), {
        "group": "en_test" if fresh else "en_dev", "lang": s["lang"], "name": s["id"],
        "ref": times(s["lines"], "s"), "end": times(s["lines"], "e"), "units": [line_units(l, s["lang"], voc) for l in s["lines"]]})
ph = [[voc[x] for p in q for x in SUB.get(p, p) if x in voc] for q in PHONES]
for s in eval_val.build(-2.0 if fresh else 0.0, fresh=fresh):
    put(s["x"], {"group": "val_" + s["lang"], "lang": s["lang"], "name": s["name"], "ref": times(s["lines"], "s"), "end": times(s["lines"], "e"),
                 "units": [[[q for i in u["ids"] for q in ph[i]] for u in l] for l in s["lines"]]})
(out / "index.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
print(len(rec), "songs")
