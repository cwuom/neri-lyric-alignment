"""Align the test set with a trained model, whole song and with known line times, and optionally store the results.

  python scripts/eval/eval_model.py runs/t1/last.pt --split dev --star 1 2 4 --prior 0 0.5 1
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import time

import numpy as np
import torch

from nla.g2p import line_ids
from nla.metrics import mean_metrics, song_metrics
from nla.listen import align, load_audio, load_model, posterior
from nla.model import Mel
from nla.paths import DATA
from nla.zipa import line_units, vocab

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--audio", default="mix", choices=["mix", "vocals"])
    ap.add_argument("--modes", nargs="*", default=["song", "line"])
    ap.add_argument("--star", type=float, nargs="*", default=None)
    ap.add_argument("--prior", type=float, nargs="*", default=[0.5])
    ap.add_argument("--onset", type=float, nargs="*", default=[0.5])
    ap.add_argument("--head", choices=["hmm", "ctc"], default="hmm")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    a.star = a.star or ([2.0, 4.0, 8.0] if a.head == "hmm" else [0.5, 1.0, 2.0])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, c = load_model(a.ckpt, dev)
    mel = Mel().to(dev)
    prior = c["prior"].cpu().numpy()
    voc = vocab() if a.head == "ctc" else None
    if voc:
        a.prior, a.onset = [0.0], [0.0]
    songs = [s for s in json.loads((DATA / "testset.json").read_text(encoding="utf-8")) if a.split in ("all", s["split"])]
    post = {}
    for s in songs:
        y = posterior(model, mel, load_audio(DATA / s["audio" if a.audio == "mix" else "vocals"]), dev, a.head)
        post[s["id"]] = (y, None, [line_units(l, s["lang"], voc) for l in s["lines"]]) if voc else (y[:, :-1], y[:, -1], [line_ids(l, s["lang"]) for l in s["lines"]])
    t0 = time.perf_counter()
    print(f"step {c['step']}  {'':15s}   mean  median   0.3 s   0.1 s  line>1s")
    for mode, star, pr, onw in itertools.product(a.modes, a.star, a.prior, a.onset):
        pred, rows = {}, {}
        for s in songs:
            lp, ons, units = post[s["id"]]
            pred[s["id"]] = align(lp if voc else (lp - pr * prior).astype(np.float32), ons, units, [l[0]["s"] for l in s["lines"]] if mode == "line" else None,
                                  s["lines"][-1][-1]["e"], star, onw)
            rows[s["id"]] = song_metrics(s["lines"], pred[s["id"]])
        m = mean_metrics(list(rows.values()))
        print(f"{a.head} {mode} star{star:g} prior{pr:g} onset{onw:g} {m['mae']:7.3f} {m['med']:7.3f} {m['p03']:7.1%} {m['p01']:7.1%} {m['line1']:7.1%}  shift {m['shift']:+.3f}", flush=True)
        if a.save:
            p = pathlib.Path(a.save); p.mkdir(parents=True, exist_ok=True)
            name = f"{pathlib.Path(a.ckpt).parent.name}_{a.audio}_{mode}" + ("_ctc" if voc else "")
            (p / f"{name}.json").write_text(json.dumps({"method": name, "songs": pred}), encoding="utf-8")
    print(f"alignment took {time.perf_counter() - t0:.1f} seconds")


if __name__ == "__main__":
    main()
