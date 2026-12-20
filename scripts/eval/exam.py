"""Store what a model hears in the exam songs: frame probabilities per song, so that alignment rules can be compared afterwards without a GPU (scripts/eval/judge.py).

  python scripts/eval/exam.py runs/t8/last.pt exams/t8/fresh --fresh
Without options: the songs used for tuning, the 6 Jamendo development songs and eval_val.build().
--fresh: songs never used for tuning, the 14 Jamendo test songs and eval_val.build(fresh=True).
--musdb: the songs of the MUSDB18 test set that have manual word times (scripts/data/make_musdb.py). --musdb-train: its training songs, which only have section times, one section is one line.
--louder 6 raises the accompaniment of MUSDB songs by 6 dB.
--jam: only the 20 English songs of JamendoLyrics, for comparison with published papers (scripts/eval/jam20.py).
--snr -8: only the a-cappella songs with accompaniment, vocals 8 dB below it.
Writes one npz per song (lp: log probabilities of the symbols, v: log odds of someone singing) and index.json: group, lang, reference times, pronunciations, text.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import eval_val
from nla.const import SR
from nla.listen import load_audio, load_model, posterior
from nla.lyrics import pieces
from nla.model import Mel
from nla.paths import DATA, MUSDB
from nla.phones import PHONES
from nla.zipa import SUB, line_units, vocab


def with_backing(d: pathlib.Path, db: float) -> np.ndarray:
    """The accompaniment is the mix minus the vocals; make it louder and add it back."""
    import soundfile as sf
    import soxr
    (m, sr), (v, _) = (sf.read(str(d / f"{n}.wav"), dtype="float32", always_2d=True) for n in ("mixture", "vocals"))
    x = soxr.resample((v + (m - v) * 10 ** (db / 20)).mean(1), sr, SR).astype(np.float32)
    return x * (.1 / (np.sqrt(np.mean(x ** 2)) + 1e-6))


def musdb(part: str, louder: float | None, voc: dict[str, int]):
    for s in json.loads((DATA / f"musdb_{part}.json").read_text(encoding="utf-8")):
        d = MUSDB / part / s["id"]
        if not (d / "mixture.wav").exists():
            print("missing", s["id"]); continue
        r = {"group": s["genre"], "name": s["id"], "lang": "en"}
        if part == "train":
            q = [(x, u) for x in s["sections"] if sum(map(len, u := line_units(pieces(x[3]), "en", voc))) > 1]
            r |= {"at": [x[:2] for x, _ in q], "units": [u for _, u in q], "text": [x[3] for x, _ in q]}
        else:
            r |= {"ref": [[u["s"] for u in l] for l in s["lines"]], "units": [line_units(l, "en", voc) for l in s["lines"]], "text": [[u["t"] for u in l] for l in s["lines"]]}
        yield with_backing(d, louder) if louder else load_audio(d / "mixture.wav"), r


def jamendo(splits: tuple[str, ...], voc: dict[str, int]):
    for s in json.loads((DATA / "testset.json").read_text(encoding="utf-8")):
        if s["split"] in splits:
            yield load_audio(DATA / s["audio"]), {"group": f"en_{s['split']}", "lang": s["lang"], "ref": [[u["s"] for u in l] for l in s["lines"]], "units": [line_units(l, s["lang"], voc) for l in s["lines"]],
                                                  "text": [[u["t"] for u in l] for l in s["lines"]]}


def acappella(snr: float, fresh: bool, voc: dict[str, int]):
    ph = [[voc[x] for p in q for x in SUB.get(p, p) if x in voc] for q in PHONES]
    for s in eval_val.build(snr, fresh=fresh):
        yield s["x"], {"group": "val_" + s["lang"], "lang": s["lang"], "ref": [[u["s"] for u in l] for l in s["lines"]], "units": [[[q for i in u["ids"] for q in ph[i]] for u in l] for l in s["lines"]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out", type=pathlib.Path)
    for k in ("fresh", "jam", "musdb", "musdb-train"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--louder", type=float)
    ap.add_argument("--snr", type=float)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model, _ = load_model(a.ckpt)
    mel, voc, rec = Mel().to("cuda"), vocab(), []

    def songs():
        if a.musdb or a.musdb_train:
            yield from musdb("test" if a.musdb else "train", a.louder, voc)
        elif a.jam:
            yield from jamendo(("dev", "test"), voc)
        else:
            if a.snr is None:
                yield from jamendo(("test" if a.fresh else "dev",), voc)
            yield from acappella(a.snr if a.snr is not None else -2.0 if a.fresh else 0.0, a.fresh, voc)

    for x, r in songs():
        q = posterior(model, mel, x, "cuda", "hmm")              # column 0 is nobody singing, the last column is not a phone
        np.savez(a.out / f"{len(rec):03d}.npz", lp=posterior(model, mel, x, "cuda", "ctc").astype(np.float16), v=(np.logaddexp.reduce(q[:, 1:-1], axis=1) - q[:, 0]).astype(np.float32))
        rec.append(r)
    (a.out / "index.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    print(len(rec), "songs")


if __name__ == "__main__":
    main()
