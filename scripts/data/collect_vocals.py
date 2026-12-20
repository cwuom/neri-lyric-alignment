"""After the vocals of a list of songs have been separated, write the manifest the packing scripts read. Songs without a vocals file are left out; safe to run again.

  python scripts/data/collect_vocals.py clips      # data/fma/clips_sources.jsonl -> data/fma/clips.jsonl
  python scripts/data/collect_vocals.py full
Expects the vocals of every song in data/fma/vocals/<id>.vocals.flac at 44.1 kHz, as long as the song. Any separation model works, see docs/data.md.
Every entry: {id, src, vocals, license, split, frames, act: loudness of the vocals per second in dB}
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from nla.paths import FMA

RATE = 44100


def loudness(x: np.ndarray) -> list[int]:
    n = x.shape[0] // RATE
    p = np.square(x[:n * RATE].astype(np.float64)).reshape(n, RATE, -1).mean(axis=(1, 2)) if n else np.zeros(0)
    return [int(round(v)) for v in 10 * np.log10(np.maximum(p, 10 ** -9.9))]


def one(d: dict) -> dict | None:
    rel = f"vocals/{d['id']}.vocals.flac"
    if not (FMA / rel).exists():
        return None
    x, sr = sf.read(str(FMA / rel), dtype="float32", always_2d=True)
    if sr != RATE:
        raise SystemExit(f"{rel}: expected {RATE} Hz, found {sr}")
    # two percent of the songs are for validation, by a hash of the id
    split = "val" if int(hashlib.sha1(d["id"].encode()).hexdigest(), 16) % 1000 < 20 else "train"
    return {"id": d["id"], "frames": len(x), "split": split, "vocals": rel, "src": d["src"], "act": loudness(x), "license": d["license"]}


def main() -> None:
    name = sys.argv[1]
    songs = [json.loads(l) for l in open(FMA / f"{name}_sources.jsonl", encoding="utf-8")]
    with ProcessPoolExecutor() as pool:
        out = [d for d in pool.map(one, songs, chunksize=16) if d]
    (FMA / f"{name}.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in out), encoding="utf-8")
    print(f"{len(out)} of {len(songs)} songs have vocals, {sum(d['frames'] for d in out) / RATE / 3600:.1f} hours")


if __name__ == "__main__":
    main()
