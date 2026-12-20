"""Let ZIPA listen to clean vocals and store its 4 most likely symbols with their probabilities per frame, for the small model to learn from. Inference only, resumable.

  python scripts/data/teacher_post.py 3 fma gts
  python scripts/data/teacher_post.py 6 gts --reuse data/old_pack    # segments with identical audio reuse the results in the old folder
Writes to NLA_PACK: <source>_t.u8: 8 bytes per frame (4 ids, 4 probabilities x255); <source>_t.npz: off, pos, frames, size (size of the audio file, to notice repacking)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nla.const import PACK, TOP
from nla.paths import DATA
from nla.teacher import posterior, session

TMP = DATA / "teacher"
AUDIO = {"fma": "fma_voc.i16", "gts": "gts.i16", "m4": "m4.i16"}


def _init() -> None:
    global SESS
    SESS = session(4)


def run(job: tuple[str, int, int]) -> np.ndarray:
    path, off, n = job
    lp, hop = posterior(SESS, np.fromfile(path, np.int16, n, offset=off * 2).astype(np.float32) / 32768)
    assert abs(hop - .02) < 1e-6
    top = np.argsort(-lp, 1)[:, :4]
    return np.concatenate([top.astype(np.uint8), np.round(np.exp(np.take_along_axis(lp, top, 1)) * 255).clip(0, 255).astype(np.uint8)], 1)


def digest(path: pathlib.Path, es: list[dict]) -> list[bytes]:
    with open(path, "rb") as f:
        return [(f.seek(e["off"] * 2), hashlib.sha1(f.read(e["n"] * 2)).digest())[1] for e in es]


def known(old: pathlib.Path, src: str) -> dict[bytes, np.ndarray]:
    """Hash of every audio segment in the old folder -> teacher output."""
    es, z = json.loads((old / f"{src}.json").read_text(encoding="utf-8")), np.load(old / f"{src}_t.npz")
    assert int(z["size"]) == (old / AUDIO[src]).stat().st_size
    rows = np.fromfile(old / f"{src}_t.u8", np.uint8).reshape(-1, 2 * TOP)
    at = {int(o): rows[p:p + n] for o, p, n in zip(z["off"], z["pos"], z["frames"])}
    es = [e for e in es if e["off"] in at]
    return {h: at[e["off"]] for h, e in zip(digest(old / AUDIO[src], es), es)}


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    args = sys.argv[2:]
    old = pathlib.Path(args[args.index("--reuse") + 1]) if "--reuse" in args else None
    args = args[:args.index("--reuse")] if old else args
    workers = int(sys.argv[1])                       # 4 threads and about 1.6 GB of memory per process
    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        for src in args:
            wav = PACK / AUDIO[src]
            size = wav.stat().st_size
            es = json.loads((PACK / f"{src}.json").read_text(encoding="utf-8"))
            if src == "fma":
                es = [e for e in es if sum(a > -45 for a in e["act"]) >= 4]
            parts = [TMP / f"{src}_{size}_{k:06d}.npy" for k in range(0, len(es), 240)]
            todo = [i for i, p in enumerate(parts) if not p.exists()]
            print(f"{src}: {len(es)} segments {sum(e['n'] for e in es) / 57.6e6:.1f} hours, to do {len(todo)} batches", flush=True)
            have = known(old, src) if old and (old / f"{src}_t.npz").exists() else {}
            key = digest(wav, es) if have else [b""] * len(es)
            if have:
                print(f"{src}: {sum(k in have for k in key)}/{len(es)} segments reuse old results", flush=True)
            t0 = time.perf_counter()
            for c, i in enumerate(todo):
                part = list(zip(es, key))[i * 240:(i + 1) * 240]
                new = pool.map(run, [(str(wav), e["off"], e["n"]) for e, k in part if k not in have], chunksize=4)
                r = [have[k] if k in have else next(new) for _, k in part]
                t = parts[i].with_suffix(".tmp")
                with open(t, "wb") as f:
                    np.save(f, np.concatenate([np.array([len(x) for x in r], np.int64).view(np.uint8).reshape(-1, 8), *r]))
                t.replace(parts[i])
                el = time.perf_counter() - t0
                if c % 2 == 1 or c == len(todo) - 1:
                    print(f"{src} {c + 1}/{len(todo)} batches, used {el / 60:.1f} minutes, remaining {el / (c + 1) * (len(todo) - c - 1) / 60:.0f} minutes", flush=True)
            lens, pos = [], 0
            with open(PACK / f"{src}_t.part", "wb") as f:
                for i, p in enumerate(parts):
                    d = np.load(p); k = len(es[i * 240:(i + 1) * 240])
                    lens += d[:k].copy().view(np.int64).ravel().tolist()
                    f.write(d[k:].tobytes()); pos += len(d) - k
            assert len(lens) == len(es) and sum(lens) == pos
            (PACK / f"{src}_t.part").replace(PACK / f"{src}_t.u8")
            np.savez(PACK / f"{src}_t.npz", off=np.array([e["off"] for e in es]), frames=np.array(lens), pos=np.cumsum([0] + lens[:-1]), size=size)
            top = np.fromfile(PACK / f"{src}_t.u8", np.uint8).reshape(-1, 8)
            print(f"{src} done: {pos / 180000:.1f} hours, share of frames that are most likely blank {(top[:, 0] == 0).mean():.1%}, median confidence of the other frames {np.median(top[top[:, 0] > 2, 4]) / 255:.2f}", flush=True)


if __name__ == "__main__":
    main()
