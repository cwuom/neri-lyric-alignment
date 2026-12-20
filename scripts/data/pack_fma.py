"""Split the 30-second FMA clips into accompaniment and vocals (vocals come from a separation model, see docs/data.md) and store them as large 16 kHz mono files.

Only CC0, public domain and CC BY tracks; everything with ShareAlike is excluded (it conflicts with the NonCommercial-ShareAlike licence of the singing data).
  python scripts/data/pack_fma.py [processes]
Reads data/fma/clips.jsonl (scripts/data/collect_vocals.py) and writes to NLA_PACK: fma_inst.i16, fma_voc.i16 (same offsets) and fma.json: {id, split, license, off, n, act: vocal loudness per second in dB}
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import soxr

from nla.paths import FMA, PACK


def work(d: dict):
    try:
        x, sr = sf.read(str(FMA / d["src"]), dtype="float32", always_2d=True)
        v, vs = sf.read(str(FMA / d["vocals"]), dtype="float32", always_2d=True)
        if sr != vs:
            x = soxr.resample(x, sr, vs)
        x, v = x.mean(1), v.mean(1)
        if abs(len(x) - len(v)) > 2000:
            return None, "length mismatch"
        n = min(len(x), len(v))
        x, v = x[:n], v[:n]
        i = x - v
        # when the two are out of step, the subtracted accompaniment would be louder than the song
        if np.sqrt(np.mean(i ** 2)) > 1.05 * np.sqrt(np.mean(x ** 2)) + 1e-4:
            return None, "louder after subtraction"
        out = [np.clip(np.round(soxr.resample(y, vs, 16000) * 32767), -32768, 32767).astype(np.int16) for y in (i, v)]
        return out, ""
    except Exception as e:  # noqa: BLE001 a few damaged files do not stop the batch
        return None, type(e).__name__


def main() -> None:
    items = [json.loads(l) for l in open(FMA / "clips.jsonl", encoding="utf-8")]
    items = [d for d in items if d.get("license") and "share" not in d["license"].lower()]
    print(f"{len(items)} tracks, {sum(d['frames'] for d in items) / 44100 / 3600:.1f} hours", flush=True)
    out = PACK; out.mkdir(parents=True, exist_ok=True)
    idx, off, why = [], 0, {}
    with open(out / "fma_inst.i16.part", "wb") as fi, open(out / "fma_voc.i16.part", "wb") as fv, ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for k, (d, (r, e)) in enumerate(zip(items, pool.map(work, items, chunksize=8))):
            if r is None:
                why[e] = why.get(e, 0) + 1
                continue
            fi.write(r[0].tobytes()); fv.write(r[1].tobytes())
            idx.append({"id": d["id"], "split": d["split"], "license": d["license"], "off": off, "n": len(r[0]), "act": d["act"]})
            off += len(r[0])
            if k % 1000 == 999:
                print(k + 1, flush=True)
    for n in ("fma_inst.i16", "fma_voc.i16"):
        (out / (n + ".part")).replace(out / n)
    (out / "fma.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    act = np.concatenate([np.array(d["act"]) for d in idx])
    print(f"written {len(idx)} tracks {off / 16000 / 3600:.1f} hours, dropped {why}; share of seconds with vocals {np.mean(act > -45):.1%}")


if __name__ == "__main__":
    main()
