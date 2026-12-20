"""Three more exams for the second model: stores the frame probabilities of both outputs, scored with the app's aligner by scripts/eval/judge.py.

  python scripts/eval/exam_languages.py runs/t8/last.pt exams/t8/languages
yue: speakers never trained on, speech turned into singing, one joined song per speaker over unseen accompaniment. Unit times come from ZIPA on the clean vocals (checked by listening again: 96% within 0.1 seconds).
zh: the two held-out M4Singer singers, real Mandarin singing. Used with yue to ask which reading the same characters should get, so both store both readings.
RWC: the 20 held-out real songs (16 Japanese, 4 English), full mix. No word times, only manual marks of when someone sings.
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import sys
import zipfile

import numpy as np

from nla.const import PACK, SR
from nla.g2p import jyutping_ipa
from nla.listen import load_model, posterior
from nla.lyrics import pieces
from nla.model import Mel
from nla.paths import DATA
from nla.synth import HELD, held
from nla.zipa import line_units, vocab

MOST = 30                                               # maximum lines per song


def mix(groups: dict[str, list[dict]], wav: str, r: np.random.Generator, fma: list[dict], snr: float = 0.0) -> list[dict]:
    """Join the lines of each group into a song with random gaps over unseen accompaniment. Lines need spans: start and end of every unit."""
    out = []
    for who, clips in sorted(groups.items()):
        if len(clips) < 8:
            continue
        t, xs, lines, clips = 4.0, [], [], clips[:MOST]
        for e in clips:
            xs.append((t, np.fromfile(PACK / wav, np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) / 32768))
            lines.append([(round(t + a, 3), round(t + b, 3)) for a, b in e["spans"]])
            t += e["n"] / SR + (r.exponential(.5) if r.random() < .8 else r.uniform(3, 12))
        n = int((t + 4) * SR); v, b = np.zeros(n, np.float32), []
        for s, x in xs:
            v[int(s * SR):int(s * SR) + len(x)] += x / (np.sqrt(np.mean(x ** 2)) + 1e-6)
        while sum(map(len, b)) < n:
            f = fma[r.integers(len(fma))]
            b.append(np.fromfile(PACK / "fma_inst.i16", np.int16, f["n"], offset=f["off"] * 2).astype(np.float32) / 32768)
        b = np.concatenate(b)[:n]
        m = v / np.sqrt(np.mean(v[np.abs(v) > 1e-4] ** 2)) + b / np.sqrt(np.mean(b ** 2)) * 10 ** (-snr / 20)
        out.append({"who": who, "text": [e["text"] for e in clips], "lines": lines, "x": (m * .1 / np.sqrt(np.mean(m ** 2))).astype(np.float32)})
    return out


def cantonese() -> dict[str, list[dict]]:
    """One song per held-out speaker."""
    g = collections.defaultdict(list)
    for e in json.loads((PACK / "yue.json").read_text(encoding="utf-8")):
        if held(e) and e["sung"] and len(e["words"]) >= 3:
            g[e["singer"] if e["src"] == "cv" else e["src"]].append(e | {"spans": [(w[0], b) for w, b in zip(e["words"], e["ends"])]})
    return g


def mandarin() -> dict[str, list[dict]]:
    """The packed data does not keep the text; recover it from the original list in the same order, requiring the same singer, title, number of syllables and length."""
    with zipfile.ZipFile(DATA / "m4singer.zip") as z:
        meta = json.loads(z.read("m4singer/meta.json"))
    text = collections.defaultdict(collections.deque)
    for x in meta:
        w = "".join(re.findall(r"[\u3400-\u9fff]", x["txt"])); who, song, _ = x["item_name"].split("#")
        text["m4-" + who, song.strip().lower(), len(w), round(sum(x["ph_dur"]), 1)].append(w)
    g, ok, miss = collections.defaultdict(list), np.load(PACK / "m4_ok.npy"), 0
    for e, k in zip(json.loads((PACK / "m4.json").read_text(encoding="utf-8")), ok):
        if not k or e["singer"] not in HELD or len(e["words"]) < 3:
            continue
        key = (e["singer"], e["song"].strip().lower(), len(e["words"]))
        q = next((text[(*key, round(e["n"] / SR + d, 1))] for d in (0, -.1, .1) if text[(*key, round(e["n"] / SR + d, 1))]), None)
        if not q:
            miss += 1; continue
        g[f"{e['singer']}/{e['song']}"].append(e | {"text": q.popleft(), "spans": [(w[0], e["ph"][w[2] - 1][2]) for w in e["words"]]})
    print("no text recovered for Mandarin ", miss, "segments")
    return g


def both(text: list[str], voc: dict[str, int]) -> tuple[list, list]:
    """Two readings of the same lyrics: Mandarin and Cantonese."""
    import ToJyutping
    zh = [line_units([{"t": c, "glue": True} for c in t], "zh", voc) for t in text]
    return zh, [[[voc[c] for c in jyutping_ipa(p.split()[0])] if p else [] for _, p in ToJyutping.get_jyutping_list(t)] for t in text]


def main() -> None:
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "data"))
    from pack_rwc import lyrics
    out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    model, _ = load_model(sys.argv[1])
    mel, voc, rec = Mel().to("cuda"), vocab(), []

    def put(x: np.ndarray, r: dict) -> None:
        np.savez(out / f"{len(rec):03d}.npz", lp=posterior(model, mel, x, "cuda", "ctc").astype(np.float16), ph=posterior(model, mel, x, "cuda", "hmm").astype(np.float16))
        rec.append(r)

    r, fma = np.random.default_rng(707), [e for e in json.loads((PACK / "fma.json").read_text(encoding="utf-8")) if e["split"] == "val"]
    for name, groups, wav in (("yue", cantonese(), "yue.i16"), ("zh", mandarin(), "m4.i16")):
        for s in mix(groups, wav, r, fma):
            zh, yue = both(s["text"], voc)
            put(s["x"], {"group": name, "lang": "yue" if name == "yue" else "zh", "name": s["who"], "ref": [[a for a, _ in l] for l in s["lines"]], "end": [[b for _, b in l] for l in s["lines"]],
                         "units": yue if name == "yue" else zh, "other": zh if name == "yue" else yue, "text": s["text"]})
    if not (PACK / "rwc.json").exists():
        (out / "index.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8"); print(len(rec), "songs, no RWC"); return
    for e in json.loads((PACK / "rwc.json").read_text(encoding="utf-8")):
        if e["split"] != "val":
            continue
        x = sum(np.fromfile(PACK / f"rwc_{k}.i16", np.int16, e["n"], offset=e["off"] * 2).astype(np.float32) for k in ("voc", "inst")) / 32768
        text = lyrics(e["id"]); units = [line_units(pieces(t), e["lang"], voc) for t in text]
        keep = [k for k, u in enumerate(units) if sum(map(len, u)) > 1]
        put((x * .1 / np.sqrt(np.mean(x ** 2))).astype(np.float32), {"group": "RWC " + e["lang"], "lang": e["lang"], "name": e["id"], "units": [units[k] for k in keep], "text": [text[k] for k in keep], "marks": e["ph"]})
    (out / "index.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    print({g: sum(r["group"] == g for r in rec) for g in dict.fromkeys(r["group"] for r in rec)}, "songs")


if __name__ == "__main__":
    main()
