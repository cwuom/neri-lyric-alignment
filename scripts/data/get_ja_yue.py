"""Download the Japanese and Cantonese data for the second model. Resumable; everything with an official checksum is checked. Read the terms of each source in THIRD_PARTY.md first.

  python scripts/data/get_ja_yue.py [folder] [only names starting with these, e.g. rwc rime]   # default data/raw/<name>/, not unpacked
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
BLOCK = 32 << 20                # large files are cut into 32 MB pieces, several at a time
HF, RAW = "https://huggingface.co", "https://raw.githubusercontent.com"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="


def open_url(url: str, span: str = ""):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python", **({"Range": f"bytes={span}"} if span else {})}), timeout=60)


def tree(repo: str, path: str) -> list[dict]:
    q = json.load(open_url(f"{HF}/api/datasets/{repo}/tree/main/{path}?recursive=true"))
    return [x for x in q if x["type"] == "file"]


def digest(p: pathlib.Path, kind: str) -> str:
    h = hashlib.new(kind)
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def block(job: tuple) -> str:
    """(url, temporary file, piece number, total size); finished pieces are kept separately, a restart only fetches the missing ones.

    Some connections slow to a near standstill without an error and one piece then holds up the whole file, so a connection that delivers less than 1 MB in 20 seconds is replaced, continuing where it stopped.
    """
    url, part, k, size = job
    dst = part.with_name(f"{part.name}.{k:04d}"); a, b = k * BLOCK, min(size, (k + 1) * BLOCK) - 1
    data, err = bytearray(), ""
    for i in range(40):
        if dst.exists() and dst.stat().st_size == b - a + 1:
            return ""
        had = len(data)
        try:
            with open_url(url, f"{a + had}-{b}") as r:
                if r.status != 206:
                    raise OSError(f"no partial downloads, status {r.status}")
                since, mark = time.monotonic(), had
                while x := r.read1(1 << 18):
                    data += x
                    if time.monotonic() - since > 20:
                        if len(data) - mark < 1 << 20:
                            raise OSError("too slow")
                        since, mark = time.monotonic(), len(data)
            if len(data) != b - a + 1:
                raise OSError("disconnected")
            dst.write_bytes(data)
        except Exception as e:  # noqa: BLE001 try again after a dropped connection
            err = f"{type(e).__name__} {e}"
            if len(data) == had:
                if i >= 7:
                    break
                time.sleep(min(30, 2 ** i))
    return "" if dst.exists() else err


def fetch(job: tuple) -> str:
    """(name/file, url, size or None, (algorithm, checksum) or None, expected first bytes)"""
    name, url, size, check, magic = job
    dst = OUT / name; part = dst.with_name(dst.name + ".part"); dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return ""
    for k in range(4):
        try:
            total = size
            if total is None:
                with open_url(url, "0-0") as r:                # only ask for the size
                    total = int(r.headers["Content-Range"].split("/")[1]) if r.status == 206 else 0
            if total > BLOCK:
                n = -(-total // BLOCK)
                with ThreadPoolExecutor(12) as pool:
                    if bad := [e for e in pool.map(block, [(url, part, i, total) for i in range(n)]) if e]:
                        raise OSError(bad[0])
                with open(part, "wb") as f:
                    for i in range(n):
                        f.write(part.with_name(f"{part.name}.{i:04d}").read_bytes())
                for i in range(n):
                    part.with_name(f"{part.name}.{i:04d}").unlink()
            else:
                with open_url(url) as r:
                    part.write_bytes(r.read())
            got = part.stat().st_size
            if total and got != total:
                raise OSError(f"wrong size, {got}/{total}")
            if magic and open(part, "rb").read(len(magic)) != magic:
                raise OSError("not the expected file")
            if check and digest(part, check[0]) != check[1]:
                raise OSError("checksum does not match")
            part.replace(dst)
            if got > 5e6:
                print(time.strftime("%H:%M:%S"), name, f"{got / 1e6:.0f} MB", "checksum ok" if check else "size ok", flush=True)
            return ""
        except Exception as e:  # noqa: BLE001
            err = f"{name}: {type(e).__name__} {e}"; print("retry", err, flush=True); time.sleep(3 * 2 ** k)
    return err


def jobs() -> list[tuple]:
    out = []
    z = next(f for f in json.load(open_url("https://zenodo.org/api/records/18656623"))["files"] if f["key"] == "RWC-P.zip")
    out.append(("rwc/RWC-P.zip", z["links"]["self"], z["size"], tuple(z["checksum"].split(":")), b"PK"))
    base = f"{RAW}/rwc-music/rwc-annotations-archive/main"
    out += [(f"rwc/notes/{n}", f"{base}/{n}", None, None, b"") for n in ("LICENSE", "README.md")]
    for x in json.load(open_url("https://api.github.com/repos/rwc-music/rwc-annotations-archive/git/trees/main?recursive=1"))["tree"]:
        if x["type"] == "blob" and x["path"].startswith(("RWC-MDB-P-2001_Lyrics/", "AIST_RWC-MDB-P-2001_VOCA_INST/")):
            out.append((f"rwc/notes/{x['path']}", f"{base}/{urllib.parse.quote(x['path'])}", x["size"], None, b""))
    out.append(("kurumi/ONIKU_KURUMI_UTAGOE_DB.zip", DRIVE + "17VOlqPKT7ssnOTCp6_ZBIWht1-h8FAt7", None, None, b"PK"))
    out.append(("ofuton/OFUTON_P_UTAGOE_DB.zip", "https://www.dropbox.com/s/iq54zcsn0a6r5ak/OFUTON_P_UTAGOE_DB.zip?dl=1", 920994432, None, b"PK"))
    for n in ("LICENSE-CC-BY", "jyut6ping3.chars.dict.yaml", "jyut6ping3.words.dict.yaml"):
        out.append((f"rime/{n}", f"{RAW}/rime/rime-cantonese/main/{n}", None, None, b""))
    for name, repo, path, want in (("cv_yue", "ming030890/common_voice_21_0_yue", "audio/yue/validated", ""), ("cv_yue", "ming030890/common_voice_21_0_yue", "transcript/yue", "validated"),
                                   ("zoengjyutgaai", "CanCLID/zoengjyutgaai", "data", "saamgwokjinji"), ("wordshk", "AlienKevin/wordshk_cantonese_speech", "", ".parquet")):
        got = [x for x in tree(repo, path) if want in x["path"]]
        print(name, len(got), "files", round(sum(x["size"] for x in got) / 1e9, 2), "GB", flush=True)
        for x in got:
            out.append((f"{name}/{x['path'].split('/')[-1]}", f"{HF}/datasets/{repo}/resolve/main/{urllib.parse.quote(x['path'])}", x["size"], ("sha256", x["lfs"]["oid"]) if x.get("lfs") else None, b""))
    return out


def main() -> None:
    q = [j for j in jobs() if len(sys.argv) < 3 or j[0].startswith(tuple(sys.argv[2:]))]
    print(len(q), "files", flush=True)
    with ThreadPoolExecutor(3) as pool:
        bad = [e for e in pool.map(fetch, q) if e]
    print("\n".join(bad) or "all downloaded")
    print(f"{sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e9:.2f} GB")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
