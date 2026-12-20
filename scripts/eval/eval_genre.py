"""Evaluation on rap and electronic music, on the full mix.

  Real songs: FMA songs never trained on, by genre. They have no lyrics, so the phones the teacher hears in the separated vocals serve as lyrics and its times as the reference;
        this therefore measures the distance to the teacher and does not see the teacher's own mistakes.
  Fast songs: Chinese, English and Japanese singing never trained on, with held notes cut short and joined at rap speed, over rap and electronic accompaniment. Unit times come from manual labels.
  Effects: real development songs with processing common in electronic music, to see how much is lost against the plain version.
  python scripts/eval/eval_genre.py runs/t3/last.pt runs/t4/last.pt [--dump runs/jobs/post_genre]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

import numpy as np
import soxr

from nla.const import FPS, PACK, SR, TOP
from nla.listen import align, load_audio, load_model, posterior
from nla.model import Mel
from nla.paths import DATA
from nla.phones import PHONES
from nla.synth import Teacher, held
from nla.zipa import SUB, line_units, vocab

KIND = {"hiphop": "real rap", "electronic": "real electronic", "other": "real other"}


def level(x: np.ndarray) -> np.ndarray:
    return (x * .1 / (np.sqrt(np.mean(x ** 2)) + 1e-6)).astype(np.float32)


def heard(rows: np.ndarray) -> list[list[tuple[list[int], float]]]:
    """Teacher output -> line -> (two phones, start second). Phones without confidence are dropped."""
    out, line, last, before = [], [], -1.0, 0
    for f, (s, p) in enumerate(zip(rows[:, 0], rows[:, TOP])):
        if s > 2 and p > 127 and s != before:
            t = f / FPS
            if line and (t - last > .6 or len(line) >= 24):
                out.append(line); line = []
            line.append((int(s), t)); last = t
        before = s
    return [[([a for a, _ in l[i:i + 2]], l[i][1]) for i in range(0, len(l), 2)] for l in out + [line] if len(l) >= 6]


def real() -> list[dict]:
    es = [e for e in json.loads((PACK / "song.json").read_text(encoding="utf-8")) if e["split"] == "val"]
    t, out, used = Teacher(PACK, "song", "song_voc.i16"), [], collections.Counter()
    for e in sorted(es, key=lambda e: -e["voiced"]):
        if used[e["id"]] >= 2:                           # at most two passages per song
            continue
        lines = heard(t.rows(e["off"]))
        if len(lines) < 8:
            continue
        used[e["id"]] += 1
        a, b = (np.fromfile(PACK / f"song_{n}.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768 for n in ("inst", "voc"))
        out.append({"group": KIND[e["kind"]], "name": e["id"], "x": level(a + b), "lines": lines, "tea": t.rows(e["off"])})
    return out


def fast(V: dict[str, int]) -> list[dict]:
    ph = [[V[c] for p in x for c in SUB.get(p, p) if c in V] for x in PHONES]
    raw = {(s, e["off"]): e for s in ("gts", "m4") for e in json.loads((PACK / f"{s}.json").read_text(encoding="utf-8"))}
    r, groups = np.random.default_rng(99), collections.defaultdict(list)
    for e in json.loads((PACK / "fast.json").read_text(encoding="utf-8")):
        if e["words"] and held(e | {"singer": e["singer"].removesuffix("/rap")}):
            groups[e["lang"], e["song"], e["singer"]].append(e)
    club = [e for e in json.loads((PACK / "song.json").read_text(encoding="utf-8")) if e["split"] == "val" and e["kind"] != "other"]
    out, count = [], collections.Counter()
    for (lang, song, singer), clips in sorted(groups.items(), key=lambda g: r.random()):
        seen, lines, xs, t = set(), [], [], 3.0
        for e in clips:
            o = raw[e["src"], e["key"]]
            units = [[q for p in o["ph"][w[1]:w[2]] if p[0] for q in ph[int(p[0])]] for w in o["words"]]
            if (key := str(units)) in seen or len(lines) >= 60:
                continue
            seen.add(key)
            xs.append((t, np.fromfile(PACK / "fast.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768))
            lines.append([(u, t + w) for u, w in zip(units, e["words"]) if u])
            t += e["n"] / SR + (r.exponential(.2) if r.random() < .85 else r.uniform(2, 8))
        if len(lines) < 6 or count[lang] >= 10:
            continue
        count[lang] += 1
        v, b = np.zeros(int((t + 3) * SR), np.float32), []
        for s, x in xs:
            v[int(s * SR):int(s * SR) + len(x)] += x
        while sum(map(len, b)) < len(v):
            f = club[r.integers(len(club))]
            b.append(np.fromfile(PACK / "song_inst.i16", np.int16, f["n"], offset=f["off"] * 2).astype(np.float32) / 32768)
        b = np.concatenate(b)[:len(v)]
        v /= np.sqrt(np.mean(v[np.abs(v) > 1e-4] ** 2)); b /= np.sqrt(np.mean(b ** 2))
        out.append({"group": "fast " + lang, "name": f"{song}/{singer}", "x": level(v + b), "lines": lines})
    return out


def effects(V: dict[str, int]) -> list[dict]:
    """The Jamendo development songs: sped up, slowed down, chopped repeats, robot voice, side chain. Written separately from the versions used in training."""
    out = []
    for s in json.loads((DATA / "testset.json").read_text(encoding="utf-8")):
        if s["split"] != "dev":
            continue
        x, v = load_audio(DATA / s["audio"]), load_audio(DATA / s["vocals"])
        lines = [[(u, w["s"]) for u, w in zip(line_units(l, s["lang"], V), l) if u] for l in s["lines"]]
        lines = [l for l in lines if l]
        n = min(len(x), len(v)); x, v = x[:n], v[:n]
        v = v * float(x @ v / (v @ v)); rest = x - v          # scale the separated vocals to their level in the song by least squares
        t = np.arange(n) / SR
        add = lambda g, y, ls=lines: out.append({"group": "effect " + g, "name": s["id"], "x": level(y), "lines": ls})
        add("plain", x)
        for g, q in (("faster x1.3", 1.3), ("slower x0.8", .8)):
            add(g, soxr.resample(x, SR * q, SR), [[(u, a / q) for u, a in l] for l in lines])
        y, r = x.copy(), np.random.default_rng(5)             # put chopped, repeated vocals into the gaps between lines
        for a, b in zip(lines, lines[1:]):
            lo, hi = int((a[-1][1] + .6) * SR), int((b[0][1] - .1) * SR)
            if hi - lo > SR // 2:
                k = int(r.uniform(.1, .3) * SR); p = int(a[0][1] * SR)
                y[lo:hi] += np.tile(v[p:p + k], (hi - lo) // k + 1)[:hi - lo]
        add("chops in gaps", y)
        S = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(v, 256), 512)[::128] * np.hanning(512), axis=1)
        saw = sum((t * f) % 1 * 2 - 1 for f in (110., 138.6, 164.8)).astype(np.float32)
        C = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(saw, 256), 512)[::128] * np.hanning(512), axis=1)
        smooth = lambda A: np.apply_along_axis(lambda z: np.convolve(z, np.ones(11) / 11, "same"), 1, np.abs(A)) + 1e-5
        fr = np.fft.irfft(C / smooth(C) * smooth(S), axis=1) * np.hanning(512); w = np.zeros(n + 1024, np.float32)
        for i, q in enumerate(fr):
            w[i * 128:i * 128 + 512] += q
        w = w[256:256 + n]
        add("robot voice", rest + w * np.sqrt(np.mean(v ** 2) / np.mean(w ** 2)))
        add("side chain", x * (1 - .8 * np.exp(-((t / .47) % 1) * 5)).astype(np.float32))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--dump", default="", help="also store the frame probabilities of the last model")
    a = ap.parse_args()
    dev, V, mel = "cuda", vocab(), Mel().to("cuda")
    sets = real() + fast(V) + effects(V)
    for g, n in collections.Counter(s["group"] for s in sets).items():
        q = [s for s in sets if s["group"] == g]
        rate = [sum(len(u) for u, _ in l[:-1]) / (l[-1][1] - l[0][1]) for s in q for l in s["lines"] if len(l) > 2 and l[-1][1] > l[0][1]]
        print(f"{g}: {n} tracks {sum(len(s['lines']) for s in q)} lines, phones per second, median {np.median(rate):.1f} 90th percentile {np.quantile(rate, .9):.1f}", flush=True)
    for ck in a.ckpt:
        model, _ = load_model(ck, dev)
        rows = collections.defaultdict(list)
        for i, s in enumerate(sets):
            lp = posterior(model, mel, s["x"], dev, "ctc"); units = [[u for u, _ in l] for l in s["lines"]]
            if a.dump and ck == a.ckpt[-1]:
                pathlib.Path(a.dump).mkdir(parents=True, exist_ok=True); np.savez(pathlib.Path(a.dump) / f"{i:03d}.npz", lp=lp.astype(np.float16))
            if 2 * sum(len(u) for l in units for u in l) + 10 > len(lp):
                continue
            w = align(lp, None, units, None, len(lp) / FPS, 1.0, 0.0)
            e = np.array([p - t for l, q in zip(s["lines"], w) for (_, t), p in zip(l, q)])
            first = np.array([abs(q[0] - l[0][1]) > 1 for l, q in zip(s["lines"], w)])
            hit = np.nan
            if "tea" in s:
                m = min(len(lp), len(s["tea"])); tea = s["tea"][:m]; k = (tea[:, 0] > 2) & (tea[:, TOP] > 127)
                hit = (lp[:m].argmax(1) == tea[:, 0])[k].mean()
            rows[s["group"]].append((np.abs(e).mean(), (np.abs(e) <= .3).mean(), (np.abs(e) <= .1).mean(), first.mean(), hit))
        for g, r in rows.items():
            r = np.array(r)
            print(f"{pathlib.Path(ck).parent.name} {g}: mean error {r[:, 0].mean():.3f}, within 0.3 s {r[:, 1].mean():.1%}, within 0.1 s {r[:, 2].mean():.1%}, line>1s {r[:, 3].mean():.1%}" + (f", frames agreeing with the teacher {r[:, 4].mean():.1%}" if not np.isnan(r[0, 4]) else ""), flush=True)
    if a.dump:
        (pathlib.Path(a.dump) / "index.json").write_text(json.dumps([{"group": s["group"], "units": [[u for u, _ in l] for l in s["lines"]], "ref": [[t for _, t in l] for l in s["lines"]]} for s in sets], ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
