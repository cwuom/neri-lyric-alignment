"""Download many files of a Hugging Face repository (standard library only). Resumable; large files are checked against their SHA-256.

  python scripts/data/get_hf.py datasets/GTSinger/GTSinger data/gtsinger --path Japanese --ends .wav .json
  python scripts/data/get_hf.py Qwen/Qwen3-ForcedAligner-0.6B models/qwen-aligner
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import pathlib
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from fetch import Progress, fetch_range

HUB = "https://huggingface.co"
UA = "python-urllib (generic downloader)"
SEG = 16 * 1024 * 1024


def request(url: str, tries: int = 12):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or min(60, 2 ** k)))
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            if k == tries - 1:
                raise
            time.sleep(min(30, 2 ** k))
    raise AssertionError


def tree(repo: str, path: str) -> list[dict]:
    url = f"{HUB}/api/{repo if repo.startswith('datasets/') else 'models/' + repo}/tree/main/{urllib.parse.quote(path)}?recursive=true&limit=1000"
    out: list[dict] = []
    while url:
        with request(url) as r:
            out += json.load(r)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = m.group(1) if m else ""
    return [x for x in out if x["type"] == "file"]


def local_name(path: str) -> str:
    """Characters that Windows does not allow in file names become underscores."""
    return "/".join(re.sub(r'[<>:"|?*]', "_", p).rstrip(". ") for p in path.split("/"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--path", nargs="*", default=[""])
    ap.add_argument("--ends", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--conns", type=int, default=12)
    a = ap.parse_args()
    files = [f for p in a.path for f in tree(a.repo, p)]
    if a.ends:
        files = [f for f in files if f["path"].endswith(tuple(a.ends))]
    if a.only:
        files = [f for f in files if f["path"] in a.only]
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not ((a.out / local_name(f["path"])).exists() and (a.out / local_name(f["path"])).stat().st_size == f["size"])]
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files {total / 1e9:.2f} GB, to download {len(todo)}", flush=True)
    prog = Progress(total, total - sum(f["size"] for f in todo))
    bad: list[str] = []
    lock = threading.Lock()

    def one(f: dict) -> None:
        dest = a.out / local_name(f["path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{HUB}/{a.repo}/resolve/main/{urllib.parse.quote(f['path'])}"
        part = dest.with_name(dest.name + ".part")
        want = (f.get("lfs") or {}).get("oid")
        h = hashlib.sha256()
        with open(part, "wb") as w:
            if f["size"] > SEG:
                for s in range(0, f["size"], SEG):
                    block = fetch_range(url, s, min(f["size"], s + SEG) - 1, on_bytes=prog.add)
                    w.write(block); h.update(block)
            else:
                for k in range(8):
                    try:
                        with request(url) as r:
                            block = r.read()
                        if len(block) == f["size"]:
                            break
                    except (OSError, http.client.HTTPException):
                        pass
                    time.sleep(min(20, 2 ** k))
                w.write(block); h.update(block); prog.add(len(block))
        if part.stat().st_size != f["size"] or (want and h.hexdigest() != want):
            with lock:
                bad.append(f["path"])
            return
        part.replace(dest)

    with ThreadPoolExecutor(a.conns) as pool:
        for fut in as_completed([pool.submit(one, f) for f in todo]):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 one failed file does not stop the others, all are reported at the end
                with lock:
                    bad.append(repr(e)[:200])
    print(f"done, failed {len(bad)}", *bad[:20], sep="\n", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
