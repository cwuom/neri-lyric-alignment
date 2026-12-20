"""Pack Cantonese recordings and text as raw material: 16 kHz mono plus the pronunciation of every character. ToJyutping picks the reading from context, then it is converted to the model's symbols.

  python scripts/data/pack_yue.py 12 [--limit maximum segments per source]
Writes to NLA_PACK: yue0.i16 and yue0.json: {singer, song, lang, off, n, text, jp, units, src}
Only sentences made entirely of Chinese characters whose readings are all known. Multi-speaker sources are split into training and validation by speaker (song holds the speaker), single-speaker sources by sentence; the number after singer is only a group.
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import pathlib
import re
import tarfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import soxr

from nla.const import PACK
from nla.g2p import jyutping_ipa
from nla.paths import RAW
from nla.zipa import vocab

R = RAW
KEEP = {"cv": 24000, "zj": 5000, "hk": 5000}            # maximum number of segments per source
PER = 45                                                # maximum segments per Common Voice speaker; the other two sources have one speaker each and are cut into groups of this size so that sampling gives them more than a sliver
PUNCT = re.compile(r"[\s，。！？、；：「」『』《》〈〉（）()…—～·,.!?;:\"'“”‘’\-]+")
V: dict[str, int] = {}


def read_text(text: str) -> tuple[str, list[str], list[list[int]]] | None:
    """(text without punctuation, Jyutping, symbols). Sentences with letters, digits or rare characters are dropped."""
    import ToJyutping
    if not V:
        V.update(vocab())
    jp = [(c, p) for c, p in ToJyutping.get_jyutping_list(text) if not PUNCT.fullmatch(c)]
    if not 3 <= len(jp) <= 32 or any(not p or " " in p or not "\u3400" <= c <= "\u9fff" for c, p in jp):
        return None
    ipa = [jyutping_ipa(p) for _, p in jp]
    units = [[V[x] for x in split(s)] for s in ipa]
    return ("".join(c for c, _ in jp), [p for _, p in jp], units) if all(units) else None


def split(ipa: str) -> list[str]:
    """"kʰɐp̚" -> k ʰ ɐ p ̚, one character at a time like the symbol table."""
    return [c for c in ipa if c in V]


def work(job: tuple) -> tuple | None:
    meta, raw, text = job
    try:
        if not (t := read_text(text)):
            return None
        x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        x = x.mean(1)
        x = (soxr.resample(x, sr, 16000) if sr != 16000 else x).astype(np.float32)
        level = np.sqrt(np.convolve(x ** 2, np.ones(400) / 400, "same"))
        loud = np.flatnonzero(level > .06 * np.quantile(level, .98))
        if not len(loud):
            return None
        x = x[max(0, loud[0] - 2400):loud[-1] + 2400]
        if not .13 * len(t[0]) < len(x) / 16000 < 16 or np.abs(x).max() < .01:
            return None
        x = x * min(.9 / np.abs(x).max(), .1 / np.sqrt(np.mean(x[np.abs(x) > .02 * np.abs(x).max()] ** 2)))
        return meta, t, np.round(x * 32767).astype(np.int16)
    except Exception:  # noqa: BLE001 a few damaged files do not stop the batch
        return None


def parquet(name: str, pat: str, key: str, limit: int):
    import pyarrow.parquet as pq
    files = sorted((R / name).glob(pat))
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files); step = max(1, int(total / (limit * 1.35)))
    i = 0
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=64):
            for d in b.to_pylist():
                i += 1
                if i % step == 0:
                    yield {"singer": f"{name}-{i // step // PER:03d}", "song": f"{name}/{d[key]}", "src": name}, d["audio"]["bytes"], d[key]


def common_voice(limit: int):
    with open(R / "cv_yue/validated.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    r, many, want = np.random.default_rng(7), collections.Counter(), {}
    for i in r.permutation(len(rows)):
        d = rows[i]
        if many[d["client_id"]] < PER and 5 <= len(PUNCT.sub("", d["sentence"])) <= 32:
            many[d["client_id"]] += 1; want[d["path"]] = (d["client_id"][:24], d["sentence"])
    for t in sorted((R / "cv_yue").glob("*.tar")):
        with tarfile.open(t) as z:
            for m in z:
                if (q := want.get(pathlib.PurePosixPath(m.name).name)):
                    yield {"singer": "cv-" + q[0], "song": "cv-" + q[0], "src": "cv"}, z.extractfile(m).read(), q[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workers", type=int); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--src", default="cv,zj,hk"); ap.add_argument("--out", default="yue0")
    a = ap.parse_args()
    PACK.mkdir(parents=True, exist_ok=True)
    idx, off = [], 0
    with open(PACK / f"{a.out}.part", "wb") as f, ProcessPoolExecutor(a.workers) as pool:
        for s in a.src.split(","):
            n = a.limit or KEEP[s]
            it = common_voice(n) if s == "cv" else parquet("zoengjyutgaai", "*.parquet", "transcription", n) if s == "zj" else parquet("wordshk", "*.parquet", "text", n)
            got = seen = 0
            while got < n:
                batch = [j for _, j in zip(range(2048), it)]
                if not batch:
                    break
                for r in pool.map(work, batch, chunksize=16):
                    seen += 1
                    if r and got < n:
                        meta, (text, jp, units), y = r
                        f.write(y.tobytes())
                        idx.append(meta | {"lang": "yue", "off": off, "n": len(y), "text": text, "jp": jp, "units": units}); off += len(y); got += 1
            q = [e for e in idx if e["src"] == {"cv": "cv", "zj": "zoengjyutgaai", "hk": "wordshk"}[s]]
            print(f"{s}: looked at {seen} segments, kept {got} segments {sum(e['n'] for e in q) / 57.6e6:.1f} hours, {len({e['singer'] for e in q})} groups", flush=True)
    (PACK / f"{a.out}.part").replace(PACK / f"{a.out}.i16")
    (PACK / f"{a.out}.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
