"""RWC Popular Music, 100 songs (80 Japanese, 20 English): real mixes with lyrics and vocal activity marks, no word times.

  python scripts/data/pack_rwc.py list            # unpack and write data/rwc/sources.jsonl, the list for vocal separation
  (separate the vocals into data/rwc/vocals/<id>.vocals.flac, see docs/data.md, then continue)
  python scripts/data/pack_rwc.py pack            # vocals, accompaniment, activity marks -> rwc_voc.i16, rwc_inst.i16, rwc.json
  (scripts/data/teacher_gpu.py rwc --full)
  python scripts/data/pack_rwc.py label runs/t8/last.pt   # fit the lyrics; lines that fit reliably constrain the teacher -> rwc_t.u8, rwc_t.npz
The activity marks were made by people and are taught as they are. The lyrics have no word times and only constrain the teacher: where a line does not fit reliably, the teacher's own hearing is used.
20 songs are held out by a hash of their number and only used for evaluation.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nla.const import FPS, PACK, SR, UNSURE, VOICED
from nla.lyrics import PIECE, pieces
from nla.paths import DATA
from nla.paths import RAW as DOWNLOADS

RAW, OUT = DOWNLOADS / "rwc", DATA / "rwc"
NOTES = RAW / "notes"
SUNG, NOT_SUNG = {"m", "f", "g"}, {"b", "s", "n"}           # other rare marks are unclear and not taught
SONGS = [f"P{i:03d}" for i in range(1, 101)]
# twenty percent each of the Japanese and the English songs, by hash
VAL = {s for g in (SONGS[:80], SONGS[80:]) for s in sorted(g, key=lambda s: hashlib.sha1(f"rwc{s}".encode()).hexdigest())[:len(g) // 5]}
MARK = re.compile(r"\s*([※☆★◎]+|[*＊]+)\s*(.*)")
AGAIN = re.compile(r"[(（]?\s*repe[ar]t\s*(?:[×xX]\s*(\d))?\s*[)）]?\s*$", re.I)


def lyrics(song: str) -> list[str]:
    """One item per line of lyrics, with repeat marks expanded and the file header and title removed."""
    rows = (NOTES / f"RWC-MDB-P-2001_Lyrics/RM-{song}.TXT").read_bytes().decode("cp932", "replace").replace("\u3000", " ").splitlines()
    rows = rows[next(i for i, l in enumerate(rows) if l.lower().startswith("rm-p")) + 1:]
    blocks, cur = [], []
    for l in rows + [""]:
        if l.strip():
            cur.append(l.strip())
        elif cur:
            blocks.append(cur); cur = []
    named, out = {}, []
    for b in blocks[1:]:                                       # the first block is the title
        key = None
        for l in b:
            if m := MARK.fullmatch(l):
                name, l = m[1].replace("＊", "*"), m[2]
                if a := AGAIN.fullmatch(l):
                    out += named.get(name, []) * int(a[1] or 1)
                    continue
                key = name; named[key] = []
            if key:
                named[key].append(l)
            out.append(l)
    return [l for l in out if PIECE.search(l)]


def marks(song: str) -> list[tuple[str, float]]:
    q = [l.split("\t") for l in (NOTES / f"AIST_RWC-MDB-P-2001_VOCA_INST/RM-{song}.VOCA_INST.TXT").read_text(errors="replace").splitlines() if "\t" in l]
    return [(l.strip().split(":")[0], float(t)) for t, l in q]


def listing() -> None:
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    src = []
    with zipfile.ZipFile(next(RAW.glob("RWC-P*.zip"))) as z:
        wav = {f"P{m[1]}": i for i in z.infolist() if (m := re.search(r"P(\d{3})\.(?:wav|flac|aiff?)$", i.filename, re.I))}
        print(len(wav), "songs", [i.filename for i in z.infolist()][:4], "missing", sorted(set(SONGS) - set(wav)))
        for s, i in sorted(wav.items()):
            p = OUT / "audio" / (s + pathlib.PurePosixPath(i.filename).suffix.lower())
            if not p.exists() or p.stat().st_size != i.file_size:
                p.write_bytes(z.read(i))
            src.append({"id": s, "src": f"audio/{p.name}"})
    (OUT / "sources.jsonl").write_text("".join(json.dumps(x) + "\n" for x in src), encoding="utf-8")


def audio(song: str) -> tuple[str, np.ndarray, np.ndarray]:
    import soundfile as sf
    import soxr
    d = next((OUT / "audio").glob(f"{song}.*"))
    x, sr = sf.read(str(d), dtype="float32", always_2d=True)
    v, vs = sf.read(str(OUT / f"vocals/{song}.vocals.flac"), dtype="float32", always_2d=True)
    x, v = x.mean(1), v.mean(1)
    if sr != vs:
        x = soxr.resample(x, sr, vs)
    n = min(len(x), len(v))
    return song, *(np.clip(np.round(soxr.resample(y, vs, SR) * 32767), -32768, 32767).astype(np.int16) for y in (v[:n], x[:n] - v[:n]))


def pack() -> None:
    idx, off, loud = [], 0, collections.defaultdict(list)
    with open(PACK / "rwc_voc.part", "wb") as fv, open(PACK / "rwc_inst.part", "wb") as fi, ProcessPoolExecutor(6) as pool:
        for s, v, i in pool.map(audio, SONGS):
            m, sec = marks(s), len(v) / SR
            ph = [[0 if k in NOT_SUNG else VOICED if k in SUNG else UNSURE, round(a, 4), round(min(b, sec), 4)] for (k, a), b in zip(m, [t for _, t in m[1:]] + [sec]) if a < sec]
            level = np.sqrt(np.mean(v.astype(np.float32) ** 2)) + 1
            for (k, a), b in zip(m, [t for _, t in m[1:]] + [sec]):
                if (y := v[int(a * SR):int(b * SR)]).size > 800:
                    loud[k] += [20 * np.log10((np.sqrt(np.mean(y.astype(np.float32) ** 2)) + 1) / level)] * max(1, int((b - a) * 10))
            fv.write(v.tobytes()); fi.write(i.tobytes())
            idx.append({"id": s, "split": "val" if s in VAL else "train", "lang": "ja" if s <= "P080" else "en", "off": off, "n": len(v), "ph": ph,
                        "voiced": round(sum(b - a for q, a, b in ph if q == VOICED), 1)}); off += len(v)
    for n in ("rwc_voc", "rwc_inst"):
        (PACK / f"{n}.part").replace(PACK / f"{n}.i16")
    (PACK / "rwc.json").write_text(json.dumps(idx), encoding="utf-8")
    for q in ("train", "val"):
        print(q, sum(e["split"] == q for e in idx), "songs", f"{sum(e['n'] for e in idx if e['split'] == q) / 57.6e6:.2f} hours, with singing {sum(e['voiced'] for e in idx if e['split'] == q) / 3600:.2f} hours")
    print("for every mark, how many decibels the separated vocals lie above the song average (median), and total seconds: ", " ".join(f"{k}:{np.median(v):+.0f}/{len(v) / 10:.0f}" for k, v in sorted(loud.items(), key=lambda x: -len(x[1]))))


def constrain(job: tuple) -> tuple[np.ndarray, list[dict]]:
    """Lines that fit reliably constrain the teacher."""
    from nla.align import ctc_align, line_conf, trusted
    from nla.guide import guided, rooms, top_rows
    e, lp, units, text = job
    spans = ctc_align(lp, units, star_cost=1.0, line_skip=2.0)
    conf = line_conf(lp, units, spans)
    rows, info = top_rows(np.exp(lp)), []
    sing = np.zeros(len(lp) + 1)
    for q, a, b in e["ph"]:
        sing[int(a * FPS):int(b * FPS)] = q == VOICED
    room = rooms([(x[0][0], x[-1][1] + 1) if (x := [y for y in s if y]) else None for s in spans], len(lp))
    for l, s, c, good, t, far in zip(units, spans, conf, trusted(conf), text, room):
        at = [x for x in s if x]
        if not at:
            info.append({"t": t, "s": -1, "e": -1, "conf": 0.0, "ok": False}); continue
        a, b = at[0][0], at[-1][1] + 1
        inside = float(sing[a:b].mean())
        ok = bool(good and inside >= .7)
        lo, hi = far
        g = guided(lp[lo:hi], [p for u in l for p in u]) if ok else None
        if g:
            rows[lo:hi] = top_rows(g[0])
        info.append({"t": t, "s": round(a / FPS, 2), "e": round(b / FPS, 2), "conf": round(c, 3), "in": round(inside, 2), "ok": bool(g), "w": [round(x[0] / FPS, 2) if x else -1 for x in s]})
    return rows, info


def label(ckpt: str) -> None:
    from nla.listen import load_model, posterior
    from nla.model import Mel
    from nla.zipa import SIZE, line_units, vocab
    es = json.loads((PACK / "rwc.json").read_text(encoding="utf-8")); z = np.load(PACK / "rwc_full.npz")
    size = (PACK / "rwc_voc.i16").stat().st_size
    assert z["size"] == size, "packed again, the teacher has to listen again"
    model, _ = load_model(ckpt)
    mel, voc, jobs, frames = Mel().to("cuda"), vocab(), [], []
    level = lambda x: x * (.1 / (np.sqrt(np.mean(x ** 2)) + 1e-6))
    for e, p, n in zip(es, z["pos"], z["frames"]):
        v, i = (np.fromfile(PACK / f"rwc_{k}.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768 for k in ("voc", "inst"))
        parts = [(.3, np.fromfile(PACK / "rwc_full.f16", np.float16, n * SIZE, offset=p * SIZE * 2).reshape(-1, SIZE).astype(np.float32).clip(-12)),
                 (.35, posterior(model, mel, level(v), "cuda", "ctc")), (.35, posterior(model, mel, level(v + i), "cuda", "ctc"))]
        m = min(len(y) for _, y in parts)
        lp = sum(w * y[:m] for w, y in parts); lp -= np.logaddexp.reduce(lp, 1, keepdims=True)
        text = lyrics(e["id"])
        units = [line_units(pieces(t), e["lang"], voc) for t in text]
        keep = [k for k, u in enumerate(units) if sum(map(len, u)) > 1]
        jobs.append((e, lp.astype(np.float32), [units[k] for k in keep], [text[k] for k in keep])); frames.append(m)
    note = {}
    with open(PACK / "rwc_t.part", "wb") as f, ProcessPoolExecutor(6) as pool:
        for (e, *_), (rows, info) in zip(jobs, pool.map(constrain, jobs)):
            f.write(rows.tobytes()); note[e["id"]] = info
    (PACK / "rwc_t.part").replace(PACK / "rwc_t.u8")
    np.savez(PACK / "rwc_t.npz", off=np.array([e["off"] for e in es]), frames=np.array(frames), pos=np.cumsum([0] + frames[:-1]), size=size)
    (OUT / "lines.json").write_text(json.dumps(note, ensure_ascii=False), encoding="utf-8")
    for l in ("ja", "en"):
        q = [(e["id"], note[e["id"]]) for e in es if e["lang"] == l]
        n = sum(len(v) for _, v in q)
        print(f"{l}: {n} lines, constrained by lyrics {sum(x['ok'] for _, v in q for x in v) / n:.1%}; trusted but mostly where nobody sings {sum(not x['ok'] and x['conf'] >= .1 for _, v in q for x in v)} lines; "
              "worst songs " + " ".join(f"{s}:{np.mean([x['ok'] for x in v]):.0%}" for s, v in sorted(q, key=lambda x: np.mean([y['ok'] for y in x[1]]))[:10]))


if __name__ == "__main__":
    {"list": listing, "pack": pack, "label": lambda: label(sys.argv[2])}[sys.argv[1]]()
