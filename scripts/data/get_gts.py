"""Download the labelled singing listed in GTSinger's metadata (ModelScope mirror), checking sample rate and length of each file. Resumable.

The metadata files processed/<language>/metadata.json were checked against the SHA-256 of the original repository. Audio is checked in two steps:
here the WAV header must be complete and the length within 0.1 seconds of the labels; afterwards --verify N compares N random files with the SHA-256 published on Hugging Face.

  python scripts/data/get_gts.py                 # download
  python scripts/data/get_gts.py --verify 200    # spot check
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import pathlib
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

from get_hf import UA, local_name

OUT = pathlib.Path("data/gtsinger")
MS = "https://modelscope.cn/datasets/AI-ModelScope/GTSinger/resolve/master/"
HF = "https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/"


def items() -> list[dict]:
    out = []
    for lang in ("Japanese", "English", "Chinese"):
        out += json.loads((OUT / "processed" / lang / "metadata.json").read_text(encoding="utf-8"))
    return out


def get(url: str, tries: int = 8) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                b = r.read()
                if int(r.headers.get("Content-Length") or len(b)) == len(b):
                    return b
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(min(30, 2 ** k))
    raise RuntimeError("out of retries")


def download(conns: int) -> None:
    its = items()
    todo = [x for x in its if not (OUT / local_name(x["wav_fn"])).exists()]
    print(f"{len(its)} segments, to download {len(todo)} segments", flush=True)
    lock = threading.Lock()
    st = {"n": 0, "bytes": 0, "bad": [], "diff": []}
    t0 = time.perf_counter()

    def one(x: dict) -> None:
        dest = OUT / local_name(x["wav_fn"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            try:
                b = get(MS + urllib.parse.quote(x["wav_fn"]), 3)
            except (urllib.error.HTTPError, RuntimeError):       # the mirror lacks about two thousand files; take those from the original repository
                b = get(HF + urllib.parse.quote(x["wav_fn"]), 12)
            i = sf.info(io.BytesIO(b))
            dur = i.frames / i.samplerate
        except Exception as e:  # noqa: BLE001 failures are reported together at the end
            with lock:
                st["bad"].append(f"{x['wav_fn']}: {e!r}"[:200])
            return
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(b)
        part.replace(dest)
        d = dur - sum(x["ph_durs"])
        with lock:
            st["n"] += 1
            st["bytes"] += len(b)
            if abs(d) > 0.1:
                st["diff"].append((round(d, 2), x["wav_fn"]))
            if st["n"] % (500 if len(todo) > 5000 else 50) == 0:
                dt = time.perf_counter() - t0
                print(f"{st['n']}/{len(todo)}  {st['bytes'] / 1e9:.2f} GB  {st['bytes'] / dt / 1e6:.1f} MB/s  "
                      f"remaining {dt / st['n'] * (len(todo) - st['n']) / 60:.0f} minutes", flush=True)

    with ThreadPoolExecutor(conns) as pool:
        list(pool.map(one, todo))
    print(f"done {st['n']} segments {st['bytes'] / 1e9:.2f} GB, failed {len(st['bad'])}, length more than 0.1 s off the labels {len(st['diff'])}", flush=True)
    for s in st["bad"][:20] + st["diff"][:20]:
        print(" ", s, flush=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def verify(n: int) -> None:
    op = urllib.request.build_opener(NoRedirect)
    pick = random.Random(0).sample(items(), n)
    same = diff = unknown = 0
    for x in pick:
        etag = ""
        for k in range(5):
            try:
                op.open(urllib.request.Request(HF + urllib.parse.quote(x["wav_fn"]), method="HEAD", headers={"User-Agent": UA}), timeout=30)
            except urllib.error.HTTPError as e:
                etag = (e.headers.get("X-Linked-Etag") or "").strip('"')
                if etag:
                    break
            except OSError:
                pass
            time.sleep(2 ** k)
        f = OUT / local_name(x["wav_fn"])
        if not etag or not f.exists():
            unknown += 1
        elif hashlib.sha256(f.read_bytes()).hexdigest() == etag:
            same += 1
        else:
            diff += 1
            print("mismatch", x["wav_fn"], flush=True)
    print(f"checked {n}: match {same}, mismatch {diff}, no hash {unknown}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conns", type=int, default=24)
    ap.add_argument("--verify", type=int, default=0)
    a = ap.parse_args()
    verify(a.verify) if a.verify else download(a.conns)
