"""Extra development set: GTSinger validation songs (songs never trained on, singers known) joined into full songs and mixed with unseen accompaniment, to measure unit start times in Chinese, English and Japanese.

When the data folder contains M4Singer, a "new singer" group is added: 8 songs from each of the two held-out singers, with no singer overlap with training.

  python scripts/eval/eval_val.py runs/s1/step11100.pt --head hmm --star 4
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np
import torch

from nla.const import PACK
from nla.listen import align, load_model, posterior
from nla.metrics import mean_metrics, song_metrics
from nla.model import SR, Mel
from nla.phones import PHONES
from nla.synth import HELD, is_val
from nla.zipa import SUB, vocab

R = PACK

LANGS = ("zh", "en", "ja", "new_singer")


def build(snr: float, clean: bool = True, max_lines: int = 40, voice=None, fresh: bool = False) -> list[dict]:
    """voice: change the vocals before mixing; timing must stay the same.

    fresh: a set never used for tuning: the remaining songs of the two held-out singers; for GTSinger the last technique of every phrase; accompaniment drawn again.
    """
    groups = collections.defaultdict(list)
    for src in ("gts", "m4"):
        if not (R / f"{src}.json").exists():
            continue
        es = json.loads((R / f"{src}.json").read_text(encoding="utf-8"))
        ok = np.load(R / f"{src}_ok.npy") if clean else np.ones(len(es), bool)
        pick = {}
        for g in HELD:                                    # chosen by a hash of the title, independent of any model score
            names = {e["song"] for e in es if e["singer"] == g}
            pick[g] = sorted(names, key=lambda n: hashlib.sha1(n.encode()).hexdigest())[8 if fresh else 0:None if fresh else 8]
        for e, k in zip(es, ok):
            if k and len(e["words"]) >= 3 and (is_val(e["song"]) if src == "gts" else e["song"] in pick.get(e["singer"], ())):
                groups[e["lang"] if src == "gts" else "new_singer", e["song"], e["singer"]].append(e | {"src": src})
    fma = [e for e in json.loads((R / "fma.json").read_text(encoding="utf-8")) if e["split"] == "val"]
    r = np.random.default_rng(2027 if fresh else 2026)
    out = []
    # the order decides which accompaniment a song gets, so a change of order or of the group names gives another exam
    for (lang, song, singer), clips in sorted(groups.items(), key=lambda g: (g[0][0] == "new_singer", g[0])):
        seen, lines, xs, t = set(), [], [], 4.0
        if fresh:
            last = {tuple(int(p[0]) for p in e["ph"] if p[0] not in (0, 255)): e for e in clips}
            clips = [last[tuple(int(p[0]) for p in e["ph"] if p[0] not in (0, 255))] for e in clips]
        for e in clips:                                   # keep only the first technique of a phrase, so that a song is not all repetitions
            key = tuple(int(p[0]) for p in e["ph"] if p[0] not in (0, 255))
            if key in seen or len(lines) >= max_lines:
                continue
            seen.add(key)
            x = np.fromfile(R / f"{e['src']}.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768
            xs.append((t, x))
            lines.append([{"s": t + w[0], "e": t + e["ph"][w[2] - 1][2], "ids": [int(p[0]) for p in e["ph"][w[1]:w[2]] if p[0] not in (0, 255)]} for w in e["words"]])
            t += len(x) / SR + (r.exponential(.5) if r.random() < .8 else r.uniform(3, 12))
        if len(lines) < 6:
            continue
        n = int((t + 4) * SR)
        v, b = np.zeros(n, np.float32), []
        for s, x in xs:
            v[int(s * SR):int(s * SR) + len(x)] += x
        if voice:
            v = voice(v)
        while sum(map(len, b)) < n:
            f = fma[r.integers(len(fma))]
            b.append(np.fromfile(R / "fma_inst.i16", np.int16, f["n"], offset=f["off"] * 2).astype(np.float32) / 32768)
        b = np.concatenate(b)[:n]
        v /= np.sqrt(np.mean(v[np.abs(v) > 1e-4] ** 2)); b /= np.sqrt(np.mean(b ** 2))
        m = v + b * 10 ** (-snr / 20)
        out.append({"lang": lang, "name": f"{song}/{singer}", "lines": lines, "x": (m * .1 / np.sqrt(np.mean(m ** 2))).astype(np.float32)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--head", choices=["hmm", "ctc"], default="hmm")
    ap.add_argument("--star", type=float, nargs="*", default=[4.0])
    ap.add_argument("--snr", type=float, default=0.0)
    ap.add_argument("--raw", action="store_true", help="also count segments with bad labels")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    songs = build(a.snr, not a.raw)
    print(", ".join(f"{l} {sum(s['lang'] == l for s in songs)} tracks {sum(len(s['lines']) for s in songs if s['lang'] == l)} lines" for l in LANGS if any(s["lang"] == l for s in songs)), f"vocals minus accompaniment {a.snr:+g} dB", flush=True)
    V = vocab() if a.head == "ctc" else None
    ph = [[V[c] for p in x for c in SUB.get(p, p) if c in V] for x in PHONES] if V else None
    mel = Mel().to(dev)
    for ck in a.ckpt:
        model, c = load_model(ck, dev)
        prior = c["prior"].cpu().numpy()
        post = [posterior(model, mel, s["x"], dev, a.head) for s in songs]
        for mode in ("song", "line"):
            for star in a.star:
                rows = collections.defaultdict(list)
                for s, y in zip(songs, post):
                    st = [l[0]["s"] for l in s["lines"]] if mode == "line" else None
                    if V:
                        units = [[[q for i in u["ids"] for q in ph[i]] for u in l] for l in s["lines"]]
                        pred = align(y, None, units, st, s["lines"][-1][-1]["e"], star, 0)
                    else:
                        pred = align((y[:, :-1] - .5 * prior).astype(np.float32), y[:, -1], [[u["ids"] for u in l] for l in s["lines"]], st, s["lines"][-1][-1]["e"], star, .5)
                    rows[s["lang"]].append(song_metrics(s["lines"], pred))
                for l in (x for x in LANGS if x in rows):
                    m = mean_metrics(rows[l])
                    print(f"{pathlib.Path(ck).parent.name} {a.head} {mode} star{star:g} {l} mean {m['mae']:.3f} median {m['med']:.3f} within 0.3 s {m['p03']:.1%} line>1s {m['line1']:.1%} shift {m['shift']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
