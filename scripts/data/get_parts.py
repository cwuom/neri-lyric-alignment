"""Download one large file in parts, resumable, with an MD5 check at the end.

  python scripts/data/get_parts.py <URL> <target> <bytes> <md5> [connections]
"""
import hashlib
import pathlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

url, dst, size, md5 = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ways, part = int(sys.argv[5]) if len(sys.argv) > 5 else 8, 16 << 20
box = dst.with_suffix(".parts"); box.mkdir(parents=True, exist_ok=True); t0 = time.time()


def get(k: int) -> None:
    a, b = k * part, min(size, (k + 1) * part) - 1; f = box / f"{k:04d}"
    for turn in range(30):
        have = f.stat().st_size if f.exists() else 0
        if have == b - a + 1:
            return
        try:
            q = urllib.request.Request(url, headers={"Range": f"bytes={a + have}-{b}", "User-Agent": "Mozilla/5.0 (dataset download)"})
            with urllib.request.urlopen(q, timeout=60) as r, open(f, "ab") as o:
                if r.status != 206:
                    raise OSError(f"no partial downloads: {r.status}")
                while x := r.read(1 << 16):
                    o.write(x)
        except OSError as e:
            print(k, turn, e, flush=True); time.sleep(min(60, 5 * (turn + 1)))
    raise SystemExit(f"part {k} cannot be downloaded")


count = -(-size // part)
with ThreadPoolExecutor(ways) as pool:
    for n, _ in enumerate(pool.map(get, range(count)), 1):
        if n % 8 == 0 or n == count:
            print(f"{n}/{count} parts, {time.time() - t0:.0f} seconds", flush=True)
h = hashlib.md5()
with open(dst, "wb") as o:
    for k in range(count):
        x = (box / f"{k:04d}").read_bytes(); h.update(x); o.write(x)
print("size", dst.stat().st_size == size, "MD5", h.hexdigest() == md5, flush=True)
if h.hexdigest() != md5:
    raise SystemExit("MD5 does not match")
for f in box.iterdir():
    f.unlink()
box.rmdir()
