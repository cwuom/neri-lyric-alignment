"""Evaluation of slurred singing on the full mix; the lyrics are the truth.

  Real: GTSinger songs never trained on. The same singer sings the same song normally and with breathy, falsetto, pharyngeal and other techniques; unit times come from manual labels, the accompaniment is identical.
  Simulated: pull the formants of the vocals towards their average, blur them over time, weaken consonants and dull the highs. Written separately from the version used in training.
        The joined validation songs and the real development songs (separated vocals processed and put back on the accompaniment) each come in a light and a heavy version.
  python scripts/eval/eval_slur.py runs/t3/last.pt runs/t4/last.pt [--dump runs/jobs/slur]
With --dump, every condition gets a folder in the format of exam.py, for scripts/eval/judge.py.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np

import eval_val
from nla.const import FPS, PACK, SR
from nla.listen import align, load_audio, load_model, posterior
from nla.model import Mel
from nla.paths import DATA
from nla.phones import PHONES
from nla.synth import is_val
from nla.zipa import SUB, line_units, vocab

GROUPS = {"Control_Group": "normal", "Breathy_Group": "breathy", "Falsetto_Group": "falsetto", "Mixed_Voice_Group": "mixed", "Pharyngeal_Group": "pharyngeal", "Glissando_Group": "glissando", "Vibrato_Group": "vibrato"}
LEVELS = {"light": (7, .3, 5., 4500.), "heavy": (15, .55, 10., 3200.)}              # frames to blur over (8 ms each), pull towards the average, consonant attenuation in dB, where the highs start to fall


def slur(x: np.ndarray, level: str) -> np.ndarray:
    """Slurred singing: mouth shapes not fully formed, syllables joined, weak consonants. Loudness contour and pitch do not change."""
    span, pull, weak, cut = LEVELS[level]
    win, hop = np.hanning(513)[:512], 128
    n = len(x); y = np.pad(x, (512, 1024))
    X = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y, 512)[::hop] * win, axis=1)
    L = np.log(np.abs(X) + 1e-5)
    c = np.fft.irfft(L, axis=1); c[:, 20:-19] = 0                            # keep the low cepstral orders only: an envelope without pitch
    E = np.fft.rfft(c, axis=1).real
    e = np.log((np.abs(X) ** 2).sum(1) + 1e-8) / 2
    w = np.exp(np.clip(e - np.quantile(e, .95), -6, 0))[:, None]              # silent frames do not enter the average
    run = lambda A: np.apply_along_axis(lambda z: np.convolve(z, np.ones(span), "same"), 0, A)
    shape = E - E.mean(1, keepdims=True)
    flat = run(shape * w) / (run(w) + 1e-6)
    near = np.ones(401)                                                       # average mouth shape over 1.6 seconds on both sides
    slow = np.apply_along_axis(lambda z: np.convolve(z, near, "same"), 0, shape * w) / (np.convolve(w[:, 0], near, "same")[:, None] + 1e-6)
    f = np.fft.rfftfreq(512, 1 / SR)
    tilt = -np.maximum(0, f - cut) / 1000 * 3 / 8.686 * 2                     # 6 dB lower per additional kilohertz
    Y = X * np.exp(np.clip((1 - pull) * flat + pull * slow - shape, -2.5, 2.5) + tilt)
    P = np.abs(X) ** 2
    hiss = P[:, f > 3000].sum(1) / (P.sum(1) + 1e-9)                          # frames dominated by high frequencies count as consonants
    Y *= np.exp(np.log(P.sum(1) + 1e-9) / 2 - np.log((np.abs(Y) ** 2).sum(1) + 1e-9) / 2)[:, None] * 10 ** (-weak * np.clip(hiss * 2 - .4, 0, 1)[:, None] / 20)
    o, z = np.fft.irfft(Y, axis=1) * win, np.zeros(len(y) + 512)
    for i, q in enumerate(o):
        z[i * hop:i * hop + 512] += q
    return (z[512:512 + n] / (win ** 2).sum() * hop).astype(np.float32)


def human(V: dict[str, int]) -> list[dict]:
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "data"))
    import pack_gts
    ph = [[V[c] for p in x for c in SUB.get(p, p) if c in V] for x in PHONES]
    meta = [x for l in ("Chinese", "English", "Japanese") for x in json.loads((pack_gts.ROOT / "processed" / l / "metadata.json").read_text(encoding="utf-8"))]
    meta = iter([x for x in meta if x["item_name"].split("#")[4] in pack_gts.KEEP])
    ok, groups = np.load(PACK / "gts_ok.npy"), collections.defaultdict(list)
    for e, k in zip(json.loads((PACK / "gts.json").read_text(encoding="utf-8")), ok):
        x = next(m for m in meta if m["singer"] == e["singer"] and json.loads(json.dumps(pack_gts.labels(m))) == [e["ph"], e["words"]])
        _, _, tech, _, group = x["item_name"].split("#")[:5]
        if k and is_val(e["song"]) and len(e["words"]) >= 3:
            groups[e["lang"], e["singer"], e["song"], tech, group].append((x["item_name"].split("#")[5], e))
    fma = [e for e in json.loads((PACK / "fma.json").read_text(encoding="utf-8")) if e["split"] == "val"]
    out = []
    for lang, singer, song, tech in sorted({k[:4] for k in groups}):
        takes = {g: dict(v) for (*k, g), v in groups.items() if tuple(k) == (lang, singer, song, tech)}
        both = sorted(set.intersection(*(set(t) for t in takes.values())))     # compare only phrases that exist in every technique
        if len(takes) < 2 or "Control_Group" not in takes or len(both) < 5:
            continue
        for g, take in takes.items():
            r = np.random.default_rng(sum(map(ord, singer + song + tech)))     # the same accompaniment for every technique
            xs, lines, t, seen = [], [], 3.0, set()
            for i in both:
                e = take[i]; units = [[q for p in e["ph"][w[1]:w[2]] if p[0] for q in ph[int(p[0])]] for w in e["words"]]
                x = np.fromfile(PACK / "gts.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768
                if str(units) in seen or not any(units):
                    continue
                seen.add(str(units))
                lines.append([(u, t + w[0]) for u, w in zip(units, e["words"]) if u]); xs.append((t, x))
                t += len(x) / SR + r.exponential(.5)
            n = int((t + 3) * SR); v, b = np.zeros(n, np.float32), []
            for s, x in xs:
                v[int(s * SR):int(s * SR) + len(x)] += x
            while sum(map(len, b)) < n:
                f = fma[r.integers(len(fma))]
                b.append(np.fromfile(PACK / "fma_inst.i16", np.int16, f["n"], offset=f["off"] * 2).astype(np.float32) / 32768)
            b = np.concatenate(b)[:n]
            m = v / np.sqrt(np.mean(v[np.abs(v) > 1e-4] ** 2)) + b / np.sqrt(np.mean(b ** 2))
            out.append({"case": "real " + GROUPS[g], "pair": tech, "group": lang, "x": (m * .1 / np.sqrt(np.mean(m ** 2))).astype(np.float32), "lines": lines})
    return out


def faked(V: dict[str, int]) -> list[dict]:
    ph, out = [[V[c] for p in x for c in SUB.get(p, p) if c in V] for x in PHONES], []
    for case, fn in (("plain", None), *((k, lambda v, k=k: slur(v, k)) for k in LEVELS)):
        for s in json.loads((DATA / "testset.json").read_text(encoding="utf-8")):
            if s["split"] != "dev":
                continue
            x = load_audio(DATA / s["audio"])
            if fn:
                v = load_audio(DATA / s["vocals"]); n = min(len(x), len(v)); x, v = x[:n], v[:n]
                v = v * float(x @ v / (v @ v)); x = x - v + fn(v)
            out.append({"case": "simulated " + case, "group": "en_dev", "x": x,
                        "lines": [[(u, w["s"]) for u, w in zip(line_units(l, s["lang"], V), l) if u] for l in s["lines"]]})
        for s in eval_val.build(0.0, voice=fn):
            out.append({"case": "simulated " + case, "group": s["lang"], "x": s["x"], "lines": [[([q for i in u["ids"] for q in ph[i]], u["s"]) for u in l] for l in s["lines"]]})
    for s in out:
        s["lines"] = [l for l in ([w for w in l if w[0]] for l in s["lines"]) if l]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    dev, V, mel = "cuda", vocab(), Mel().to("cuda")
    sets = human(V) + faked(V)
    for c, n in collections.Counter(s["case"] for s in sets).items():
        print(f"{c}: {n} tracks {sum(len(s['lines']) for s in sets if s['case'] == c)} lines", flush=True)
    for ck in a.ckpt:
        name, model = pathlib.Path(ck).parent.name, load_model(ck, dev)[0]
        rows, saved = collections.defaultdict(list), collections.defaultdict(list)
        for s in sets:
            lp, units = posterior(model, mel, s["x"], dev, "ctc"), [[u for u, _ in l] for l in s["lines"]]
            if a.dump:
                d = pathlib.Path(a.dump) / name / s["case"].replace(" ", "_"); d.mkdir(parents=True, exist_ok=True)
                q = posterior(model, mel, s["x"], dev, "hmm"); np.savez(d / f"{len(saved[d]):03d}.npz", lp=lp.astype(np.float16), v=(np.logaddexp.reduce(q[:, 1:-1], axis=1) - q[:, 0]).astype(np.float32)); saved[d].append({"group": s["group"], "units": units, "ref": [[t for _, t in l] for l in s["lines"]]})
            w = align(lp, None, units, None, len(lp) / FPS, 1.0, 0.0)
            e = np.array([p - t for l, q in zip(s["lines"], w) for (_, t), p in zip(l, q)])
            # At the true positions, how much probability the model gives the right pronunciation: the highest value within 0.1 seconds of every unit
            heard = [np.mean([max(lp[max(0, int(t * FPS) - 5 + 2 * i):int(t * FPS) + 10 + 2 * i, q].max(initial=-7), -7) for i, q in enumerate(u)]) for l in s["lines"] for u, t in l]
            rows[s["case"], s.get("pair", ""), s["group"]].append((np.abs(e).mean(), (np.abs(e) <= .3).mean(), (np.abs(e) <= .1).mean(), np.mean([abs(q[0] - l[0][1]) > 1 for l, q in zip(s["lines"], w)]), np.exp(np.mean(heard))))
        for d, r in saved.items():
            (d / "index.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        show = lambda t, r: print(f"{name} {t}: {len(r)} songs, mean error {np.mean(r, 0)[0]:.3f}, within 0.3 s {np.mean(r, 0)[1]:.1%}, within 0.1 s {np.mean(r, 0)[2]:.1%}, line>1s {np.mean(r, 0)[3]:.1%}, hears the right pronunciation {np.mean(r, 0)[4]:.2f}", flush=True)
        for case in dict.fromkeys(k[0] for k in rows):
            part = {k: v for k, v in rows.items() if k[0] == case}
            show(case, sum(part.values(), []))
            for g in dict.fromkeys(k[2] for k in part):
                if case.startswith("simulated"):
                    show(f"  {case} {g}", sum((v for k, v in part.items() if k[2] == g), []))
        for tech in dict.fromkeys(k[1] for k in rows if k[1]):               # paired comparison on the same songs
            for case in dict.fromkeys(k[0] for k in rows if k[1] == tech):
                show(f"  paired {tech} {case}", sum((v for k, v in rows.items() if k[0] == case and k[1] == tech), []))


if __name__ == "__main__":
    main()
