"""Make fast vocals offline: GTSinger's spoken parts plus Chinese, English and Japanese singing with the held notes cut short, then time-stretched without pitch change. Labels come from the teacher listening to the result.

  python scripts/data/pack_fast.py 10          # 10 processes
Writes to NLA_PACK: fast.i16 and fast.json: {singer, song, lang, off, n, ph: [], words: [[start second, index of the unit in the original]], src}
In the validation set (split by song title and singer, as everywhere else) the shortened singing keeps the start time of every unit for evaluation.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import soxr

from get_hf import local_name
from nla.const import PACK
from nla.paths import DATA
from nla.fast import rap, tempo
from nla.phones import VOWELS
from nla.synth import held

ROOT = DATA / "gtsinger"


def speech(job):
    x, seed = job
    r = np.random.default_rng(seed)
    y, sr = sf.read(str(ROOT / local_name(x["speech_fn"])), dtype="float32", always_2d=True)
    y = soxr.resample(y.mean(1), sr, 16000).astype(np.float32)
    loud = np.flatnonzero(np.abs(y) > .02 * np.abs(y).max())
    y = y[max(0, loud[0] - 800):loud[-1] + 1600]
    meta = {"singer": x["singer"] + "/say", "song": x["item_name"].split("#")[3], "lang": {"Chinese": "zh", "English": "en", "Japanese": "ja"}[x["language"]], "src": "say", "words": []}
    return [(meta, tempo(y, q)) for q in (r.uniform(1.0, 1.3), r.uniform(1.3, 1.75))]


def sung(job):
    src, e, seed = job
    r = np.random.default_rng(seed)
    x = np.fromfile(PACK / f"{src}.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768
    y, ws = rap(x, np.array(e["ph"]), np.array([w[0] for w in e["words"]]), VOWELS, r)
    q = 1.0 if held(e) else float(r.uniform(1.0, 1.25))
    return [({"singer": e["singer"] + "/rap", "song": e["song"], "lang": e["lang"], "src": src, "key": e["off"], "words": [round(float(w) / q, 4) for w in ws]}, tempo(y, q))]


def main() -> None:
    meta = [x for l in ("Chinese", "English", "Japanese") for x in json.loads((ROOT / "processed" / l / "metadata.json").read_text(encoding="utf-8"))]
    say = [x for x in {x["speech_fn"]: x for x in meta if x.get("speech_fn")}.values() if (ROOT / local_name(x["speech_fn"])).exists()]
    sing = []
    for src in ("gts", "m4"):
        es, ok = json.loads((PACK / f"{src}.json").read_text(encoding="utf-8")), np.load(PACK / f"{src}_ok.npy")
        sing += [(src, e) for e, k in zip(es, ok) if k and len(e["words"]) >= 3]
    print(f"speech {len(say)} segments, singing {len(sing)} segments", flush=True)
    idx, off, sec = [], 0, {}
    with open(PACK / "fast.i16.part", "wb") as f, ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for fn, jobs in ((speech, [(x, [1, k]) for k, x in enumerate(say)]), (sung, [(s, e, [2, k]) for k, (s, e) in enumerate(sing)])):
            for rs in pool.map(fn, jobs, chunksize=16):
                for m, y in rs:
                    if len(y) < 8000:
                        continue
                    y = y * .5 / (np.abs(y).max() + 1e-6)
                    f.write(np.round(y * 32767).astype(np.int16).tobytes())
                    idx.append(m | {"off": off, "n": len(y), "ph": []}); off += len(y)
                    k = m["lang"], m["src"]; sec[k] = sec.get(k, 0) + len(y) / 57.6e6
    (PACK / "fast.i16.part").replace(PACK / "fast.i16")
    (PACK / "fast.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print(f"{len(idx)} segments {off / 57.6e6:.1f} hours", {"/".join(k): round(v, 2) for k, v in sorted(sec.items())})


if __name__ == "__main__":
    main()
