"""Build the three packed data sets of the released models from the downloads, step by step. Finished steps are skipped, so it can be stopped and started again.

  python scripts/data/prepare.py pack1             # for t3: FMA clips, GTSinger, M4Singer
  python scripts/data/prepare.py pack2             # for t6, t8 and t9: pack1 + whole FMA songs + fast vocals
  python scripts/data/prepare.py pack3             # for t13: pack2 with repaired labels + Cantonese, Japanese, RWC, Lem, CSD, MUSDB18, generated songs. Needs runs/t8/last.pt
  python scripts/data/prepare.py pack3 csd lem     # only these sources
  python scripts/data/prepare.py pack1 --dry-run   # only print the steps
Downloads, licences and the separation of vocals come first and are described in docs/data.md. Files that do not change between the sets are hard links and take no extra space.
Set NLA_ORT_PYTHON to the interpreter of another environment when onnxruntime-gpu lives there; its CUDA version often differs from the one PyTorch needs.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time

from nla.paths import DATA

HERE, LABELLER = pathlib.Path(__file__).resolve().parent, "runs/t8/last.pt"
SOURCES = ("held", "rock", "yue", "ja2", "rwc", "lem", "csd", "musdb", "ace")


class Builder:
    def __init__(self, pack: pathlib.Path, dry: bool) -> None:
        self.pack, self.dry = pack, dry

    def run(self, done: str, script: str, *args: str) -> None:
        """Run a script unless the file it writes last already exists. Without such a file it always runs."""
        if done and (self.pack / done).exists():
            print("already there:", done); return
        exe = os.environ.get("NLA_ORT_PYTHON", sys.executable) if script == "teacher_gpu.py" else sys.executable
        print(time.strftime("%H:%M:%S"), "==", script, *args, flush=True)
        if not self.dry:
            # an environment of its own does not have this package installed, so its folder is passed along
            subprocess.run([exe, "-u", str(HERE / script), *args], check=True, env=os.environ | {"NLA_PACK": str(self.pack), "PYTHONUTF8": "1", "PYTHONPATH": str(HERE.parents[1])})

    def link(self, old: pathlib.Path, skip) -> None:
        if self.dry:
            print("link", old, "->", self.pack); return
        if not old.exists():
            raise SystemExit(f"{old} is missing, build it first")
        self.pack.mkdir(parents=True, exist_ok=True)
        for f in old.iterdir():
            if f.is_file() and f.suffix not in (".part", ".f16") and not skip(f.name) and not (self.pack / f.name).exists():
                os.link(f, self.pack / f.name)

    def drop(self, name: str) -> None:
        """The full teacher output takes a lot of space and is only needed for the step before."""
        if not self.dry:
            for x in (".npz", ".f16"):
                (self.pack / f"{name}_full{x}").unlink(missing_ok=True)


def pack1(b: Builder) -> None:
    b.run("fma.json", "pack_fma.py", "6")
    b.run("gts.json", "pack_gts.py")
    b.run("m4.json", "pack_m4.py")
    for s in ("fma", "gts", "m4"):
        b.run(f"{s}_t.npz", "teacher_post.py", "6", s)
    b.run("gts_ok.npy", "clean_labels.py", "gts")
    b.run("m4_ok.npy", "clean_labels.py", "m4")
    b.run("", "check_teacher.py")


def pack2(b: Builder) -> None:
    b.link(DATA / "pack1", lambda n: n.endswith(".npz") and not n.endswith("_t.npz"))          # the other npz files are indexes and are made again
    b.run("song.json", "pack_full.py", "9")
    b.run("fast.json", "pack_fast.py", "12")
    for s in ("song", "fast"):
        b.run(f"{s}_t.npz", "teacher_gpu.py", s)


def pack3(b: Builder, only: list[str]) -> None:
    b.link(DATA / "pack2", lambda n: n in ("gts.json", "gts.npz", "m4.json", "m4.npz"))
    for what in only:
        if what == "held":                                   # held notes that the labels mark as "nobody sings"
            for s in ("gts", "m4"):
                b.run(f"{s}.json", "fix_held.py", str(DATA / "pack2"), s, "--workers", "5", "--out", str(b.pack / f"{s}.json"))
        elif what == "rock":                                 # loud accompaniment by real bands, for --harsh and --loud
            b.run("song_rock.npy", "fma_rock.py")
        elif what == "yue":
            b.run("yue0.json", "pack_yue.py", "8")
            if not (b.pack / "yue.json").exists():
                b.run("yue0_full.npz", "teacher_gpu.py", "yue0", "--full")
            b.run("yue.json", "sing_yue.py", "10")
            b.drop("yue0")
        elif what in ("ja2", "lem", "csd"):
            b.run(f"{what}.json", f"pack_{what}.py")
            b.run(f"{what}_t.npz", "teacher_gpu.py", what)
            b.run(f"{what}_ok.npy", "clean_labels.py", what)
        else:                                                # whole songs with lyrics but without word times: the teacher's full output is aligned with the lyrics
            name, script, more = ("rwc", "pack_rwc.py", []) if what == "rwc" else (f"lyr_{what}", "pack_lyr.py", [what])
            b.run(f"{name}.json", script, "list", *more)
            if what in ("rwc", "ace") and not b.dry and not any((DATA / what / "vocals").rglob("*.vocals.flac")):
                print(f"{what}: separate the vocals of the songs in the list into {DATA / what / 'vocals'}, then run this again (docs/data.md)"); continue
            b.run(f"{name}.json", script, "pack", *more)
            if not (b.pack / f"{name}_t.npz").exists():
                b.run(f"{name}_full.npz", "teacher_gpu.py", name, "--full")
            b.run(f"{name}_t.npz", script, "label", *more, LABELLER)
            b.drop(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["pack1", "pack2", "pack3"])
    ap.add_argument("sources", nargs="*", metavar="source", help="only for pack3: " + " ".join(SOURCES))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if set(a.sources) - set(SOURCES) or (a.sources and a.what != "pack3"):
        ap.error("unknown source")
    b = Builder(DATA / a.what, a.dry_run)
    if not a.dry_run:
        b.pack.mkdir(parents=True, exist_ok=True)
    if a.what == "pack3":
        pack3(b, a.sources or list(SOURCES))
    else:
        {"pack1": pack1, "pack2": pack2}[a.what](b)
    print(time.strftime("%H:%M:%S"), a.what, "finished", flush=True)


if __name__ == "__main__":
    main()
