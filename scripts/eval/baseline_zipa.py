"""Baseline: the teacher (ZIPA-CR small) with this project's whole-song CTC alignment, on the Jamendo songs. Inference only.

  python scripts/eval/baseline_zipa.py --audio mix --split test
"""
from __future__ import annotations

import argparse
import json

from nla.align import ctc_align, fill
from nla.listen import load_audio
from nla.metrics import mean_metrics, song_metrics
from nla.paths import DATA
from nla.teacher import posterior, session
from nla.zipa import line_units, vocab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", choices=["mix", "vocals"], default="mix")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--star", type=float, default=1.0)
    a = ap.parse_args()
    sess, voc, rows = session(), vocab(), []
    for s in json.loads((DATA / "testset.json").read_text(encoding="utf-8")):
        if a.split not in ("all", s["split"]):
            continue
        lp, hop = posterior(sess, load_audio(DATA / s["audio" if a.audio == "mix" else "vocals"], level=False))
        pred = [[round(t * hop, 3) for t in l] for l in fill(ctc_align(lp, [line_units(l, s["lang"], voc) for l in s["lines"]], star_cost=a.star))]
        rows.append(song_metrics(s["lines"], pred))
        print(s["id"], f"mean {rows[-1]['mae']:.3f}", flush=True)
    m = mean_metrics(rows)
    print(f"{len(rows)} songs: mean {m['mae']:.3f} median {m['med']:.3f} within 0.3 s {m['p03']:.1%} line>1s {m['line1']:.1%}")


if __name__ == "__main__":
    main()
