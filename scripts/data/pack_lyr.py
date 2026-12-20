"""Whole songs that have lyrics but no word times, packed as training data. One set of files per source: lyr_<source>_*.

  python scripts/data/pack_lyr.py list musdb|ace           # write the list data/lyr/<source>.jsonl
  (ace only: separate the vocals into data/ace/vocals/<name>.vocals.flac, see docs/data.md; MUSDB has true stems)
  python scripts/data/pack_lyr.py pack <source>            # resample to 16 kHz -> lyr_<source>_voc.i16, _inst.i16, .json
  (scripts/data/teacher_gpu.py lyr_<source> --full)
  python scripts/data/pack_lyr.py label <source> runs/t8/last.pt      # fit the lyrics; lines that fit reliably constrain the teacher -> _t.u8, _t.npz

ace: Mandarin, Cantonese, Japanese and English songs generated from given lyrics with ACE-Step.
musdb: training part of MUSDB18, real singers and songs; vocals are the true stems and the lyrics have section times (CC BY-NC-SA 4.0, non-commercial research only).
The generated songs may skip, repeat or change lyrics, so lines that do not fit reliably are not used and the teacher's own hearing is kept.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nla.const import FPS, PACK, SR
from nla.lyrics import PIECE, pieces
from nla.paths import DATA, MUSDB

LIST, ACE = DATA / "lyr", DATA / "ace"
TAG, ASIDE = re.compile(r"\[[^\]]*\]"), re.compile(r"[(（]([^)）]*)[)）]")
COST = 3.0                                                 # drop the lyrics when they cost more than this per phone above what the teacher hears by itself
MAX = 250                                                  # at most this many seconds per song


def clean(text: str) -> list[str]:
    """Remove section marks. Fillers in brackets become lines of their own, so the whole line can be skipped when they are not sung."""
    out = []
    for l in TAG.sub("\n", text).splitlines():
        for k, p in enumerate(ASIDE.split(l)):             # odd items are inside brackets
            if p := p.strip(" ,，.-–—*_~♪\t"):
                out.append(p)
    return [l for l in out if re.search(r"[A-Za-z0-9\u3040-\u30ff\u3400-\u9fff]", l)]


def listing(src: str) -> None:
    rows = []
    if src == "ace":
        rows = [{"id": d["name"], "path": str(ACE / f"{d['name']}.flac"), "vocals": str(ACE / f"vocals/{d['name']}.vocals.flac"), "lang": d["lang"], "kind": {"rap": "hiphop", "shouted": "hard"}.get(d["kind"], d["kind"]), "text": clean(d["lyrics"])}
                for d in map(json.loads, open(ACE / "list.jsonl", encoding="utf-8"))]
    elif src == "musdb":
        for d in json.loads((DATA / "musdb_train.json").read_text(encoding="utf-8")):
            rows.append({"id": d["id"], "path": str(MUSDB / "train" / d["id"] / "mixture.wav"), "vocals": str(MUSDB / "train" / d["id"] / "vocals.wav"), "lang": "en",
                         "kind": {"Rap": "hiphop", "Electronic": "electronic", "Heavy Metal": "hard"}.get(d["genre"], "other"), "text": [s[3] for s in d["sections"]], "at": [s[:2] for s in d["sections"]]})
    miss = [d["id"] for d in rows if not pathlib.Path(d["path"]).exists()]
    rows = [d for d in rows if d["id"] not in set(miss) and len(d["text"]) >= 4]
    LIST.mkdir(exist_ok=True)
    (LIST / f"{src}.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in rows), encoding="utf-8")
    print(src, len(rows), "songs", dict(collections.Counter((d["lang"], d["kind"]) for d in rows)), "file not found", len(miss))


def stereo(path: str | pathlib.Path) -> np.ndarray:
    """[2, samples] at 44.1 kHz, at most MAX seconds."""
    import soundfile as sf
    import soxr
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
    return (x if sr == 44100 else soxr.resample(x, sr, 44100, quality="HQ").astype(np.float32)).T[:, :MAX * 44100]


def work(d: dict) -> tuple[dict, np.ndarray | None, np.ndarray | None, str]:
    import soxr
    down = lambda y: np.clip(np.round(soxr.resample(y.mean(0), 44100, SR) * 32767), -32768, 32767).astype(np.int16)
    try:
        x, v = stereo(d["path"]), stereo(d["vocals"])
    except Exception as e:  # noqa: BLE001 a few damaged files do not stop the batch
        return d, None, None, type(e).__name__
    n = min(x.shape[1], v.shape[1])
    return d, down(v[:, :n]), down(x[:, :n] - v[:, :n]), ""


def pack(src: str) -> None:
    """Resample vocals and accompaniment in the order of the list. Songs whose vocals have not been separated are left out."""
    rows = [json.loads(l) for l in open(LIST / f"{src}.jsonl", encoding="utf-8")]
    idx, off, why = [], 0, collections.Counter()
    new = lambda k: PACK / f"lyr_{src}_{k}.part"
    with open(new("voc"), "wb") as fv, open(new("inst"), "wb") as fi, ProcessPoolExecutor(6) as pool:
        for d, a, b, e in pool.map(work, rows):
            if a is None:
                why[e] += 1; continue
            act = np.abs(a[:len(a) // 800 * 800].reshape(-1, 800).astype(np.float32)).mean(1) > 330      # about -40 dB
            if act.mean() < .12:
                why["too few vocals"] += 1; continue
            fv.write(a.tobytes()); fi.write(b.tobytes())
            idx.append({k: d[k] for k in ("id", "lang", "kind", "text", "at") if k in d} | {"off": off, "n": len(a), "voiced": round(float(act.mean() * len(a) / SR), 1),
                        "split": "val" if int(hashlib.sha1(d["text"][0].encode()).hexdigest(), 16) % 1000 < 30 else "train"}); off += len(a)
            if len(idx) % 100 == 0:
                print(f"{len(idx)} songs, {off / 3600 / SR:.1f} hours", flush=True)
    for k in ("voc", "inst"):
        new(k).replace(PACK / f"lyr_{src}_{k}.i16")
    (PACK / f"lyr_{src}.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print(src, len(idx), "songs", f"{off / 3600 / SR:.1f} hours, with vocals {sum(e['voiced'] for e in idx) / 3600:.1f} hours", dict(collections.Counter((e["lang"], e["kind"]) for e in idx)), "not used", dict(why))


def constrain(job: tuple) -> tuple[np.ndarray, list[dict]]:
    """Lines that fit reliably constrain the teacher. With section times, fit inside each window; without, fit the whole song and allow lines to be skipped."""
    from nla.align import ctc_align, line_conf, trusted
    from nla.guide import guided, rooms, top_rows
    e, lp, units, keep = job
    if "at" in e:
        spans, conf = [], []
        for u, k in zip(units, keep):
            a, b = max(0, int((e["at"][k][0] - .7) * FPS)), min(len(lp), int((e["at"][k][1] + .7) * FPS))
            if b - a < 2 * sum(map(len, u)) + 4:
                spans.append([None] * len(u)); conf.append(0.0); continue
            s = ctc_align(lp[a:b], [u], star_cost=1.0); conf += line_conf(lp[a:b], [u], s)
            spans.append([x and (x[0] + a, x[1] + a) for x in s[0]])
        good = [c >= .06 for c in conf]                    # the window is already fixed, so the threshold can be lower
    else:
        spans = ctc_align(lp, units, star_cost=1.0, line_skip=2.0); conf = line_conf(lp, units, spans); good = trusted(conf)
    rows, info = top_rows(np.exp(lp)), []
    room = rooms([(x[0][0], x[-1][1] + 1) if (x := [y for y in s if y]) else None for s in spans], len(lp))
    for l, s, c, g, k, far in zip(units, spans, conf, good, keep, room):
        at = [x for x in s if x]
        # lines squeezed together or stretched too far are mostly lyrics that were not sung
        n, w = sum(map(len, l)), at[-1][1] + 1 - at[0][0] if at else 0
        if not at or not g or not 2 <= w / n <= 60:
            info.append({"k": k, "s": -1.0, "e": -1.0, "conf": round(c, 3)}); continue
        a, b = at[0][0], at[-1][1] + 1
        lo, hi = far
        q = guided(lp[lo:hi], [p for u in l for p in u])
        if q and q[2] <= COST:
            rows[lo:hi] = top_rows(q[0]); info.append({"cost": round(q[2], 2), "k": k, "s": round(a / FPS, 2), "e": round(b / FPS, 2), "conf": round(c, 3), "u": [[x[0], x[1] + 1] for x in at]})
        else:
            info.append({"k": k, "s": -1.0, "e": -1.0, "conf": round(c, 3)})
    return rows, info


def marks(v: np.ndarray, info: list[dict], stem: bool) -> list[list]:
    """Where someone sings and where nobody does; the rest is left open. Singing: the span of every unit in reliably fitted lines, joined when close together.

    stem: v is a true stem. Then 0.6 seconds or more of near silence in it means nobody sings; separated vocals miss breathy and screamed parts and cannot be used like that.
    """
    from nla.const import VOICED
    out = []
    for l in info:
        for a, b in l.pop("u", []):
            if out and 0 <= a - out[-1][2] <= 15:
                out[-1][2] = max(out[-1][2], b)
            else:
                out.append([VOICED, a, b])
    if not stem:
        return [[q, round(a / FPS, 2), round(b / FPS, 2)] for q, a, b in out]
    sung = np.zeros(len(v) * FPS // SR + 2, bool)
    for _, a, b in out:
        sung[a:b] = True
    hop = SR // FPS
    r = np.sqrt(np.square(v[:len(v) // hop * hop].astype(np.float32)).reshape(-1, hop).mean(1))
    quiet = (r < max(20.0, .006 * float(np.percentile(r, 95)))) & ~sung[:len(r)]       # 44 dB below the loud parts
    edge = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(np.int8), [0]])))
    out += [[0, a + 5, b - 5] for a, b in edge.reshape(-1, 2) if b - a >= 30]
    return [[q, round(a / FPS, 2), round(b / FPS, 2)] for q, a, b in sorted(out, key=lambda x: x[1])]


def units_of(text: str, lang: str, voc: dict[str, int]) -> list[list[int]]:
    """The symbols of every unit in a line. Cantonese is read by Jyutping, English words inside it as English."""
    from nla.zipa import line_units
    if lang != "yue":
        return line_units(pieces(text), lang, voc)
    import ToJyutping

    from nla.g2p import jyutping_ipa
    read, at, out = {}, 0, []
    for c, p in ToJyutping.get_jyutping_list(text):
        read[at] = p; at += len(c)
    for m in PIECE.finditer(text):
        if re.match(r"[A-Za-z0-9]", m[0]):
            out += line_units([{"t": m[0], "glue": False}], "en", voc)
        else:
            out.append([voc[c] for c in jyutping_ipa(p.split()[0]) if c in voc] if (p := read.get(m.start())) else [])
    return out


def label(src: str, ckpts: list[str]) -> None:
    from nla.listen import load_model, posterior
    from nla.model import Mel
    from nla.zipa import SIZE, vocab
    name = f"lyr_{src}"
    es = json.loads((PACK / f"{name}.json").read_text(encoding="utf-8")); z = np.load(PACK / f"{name}_full.npz"); size = (PACK / f"{name}_voc.i16").stat().st_size
    assert z["size"] == size, "packed again, the teacher has to listen again"
    nets = [load_model(p)[0] for p in ckpts]
    mel, voc = Mel().to("cuda"), vocab()
    level = lambda x: x * (.1 / (np.sqrt(np.mean(x ** 2)) + 1e-6))

    def jobs():
        for e, p, n in zip(es, z["pos"], z["frames"]):
            v, i = (np.fromfile(PACK / f"{name}_{k}.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768 for k in ("voc", "inst"))
            parts = [(.3, np.fromfile(PACK / f"{name}_full.f16", np.float16, n * SIZE, offset=p * SIZE * 2).reshape(-1, SIZE).astype(np.float32).clip(-12))]
            parts += [(.35 / len(nets), posterior(m, mel, level(x), "cuda", "ctc")) for m in nets for x in (v, v + i)]
            m = min(len(y) for _, y in parts); lp = sum(w * y[:m] for w, y in parts); lp -= np.logaddexp.reduce(lp, 1, keepdims=True)
            units = [units_of(t, e["lang"], voc) for t in e["text"]]
            keep = [k for k, u in enumerate(units) if sum(map(len, u)) > 1]
            yield e, lp.astype(np.float32), [units[k] for k in keep], keep
    frames, stat, wait = [], collections.defaultdict(list), collections.deque()
    with open(PACK / f"{name}_t.part", "wb") as f, ProcessPoolExecutor(6) as pool:
        def done():
            e, j = wait.popleft(); rows, info = j.result()
            f.write(rows.tobytes()); frames.append(len(rows))
            e["ph"] = marks(np.fromfile(PACK / f"{name}_voc.i16", np.int16, e["n"], offset=e["off"] * 2), info, src == "musdb"); e["lines"] = info
            e["good"] = round(sum(x["s"] >= 0 for x in info) / max(1, len(info)), 3); stat[e["lang"], e["kind"]].append(e["good"])
        for q in jobs():
            wait.append((q[0], pool.submit(constrain, q)))
            if len(wait) > 18:
                done()
        while wait:
            done()
    (PACK / f"{name}_t.part").replace(PACK / f"{name}_t.u8")
    np.savez(PACK / f"{name}_t.npz", off=np.array([e["off"] for e in es]), frames=np.array(frames), pos=np.cumsum([0] + frames[:-1]), size=size)
    (PACK / f"{name}.json").write_text(json.dumps(es, ensure_ascii=False), encoding="utf-8")
    for k, v in sorted(stat.items()):
        print(src, *k, len(v), f"songs, share of lines that use the lyrics: mean {np.mean(v):.0%}, median {np.median(v):.0%}, songs below thirty percent {np.mean(np.array(v) < .3):.0%}")


if __name__ == "__main__":
    c, src = sys.argv[1:3]
    {"list": lambda: listing(src), "pack": lambda: pack(src), "label": lambda: label(src, sys.argv[3:])}[c]()
