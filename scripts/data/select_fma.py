"""Choose FMA tracks by licence. Writes the list of files to take out of the remote ZIP, and the list of songs whose vocals have to be separated.

  python scripts/data/select_fma.py --zip fma_large --name clips      # 30-second clips
  python scripts/data/select_fma.py --zip fma_full --name full        # whole songs
Reads data/fma/fma_metadata/tracks.csv; writes data/fma/<name>_members.txt and <name>_sources.jsonl.
Kept: CC0, public domain, CC BY. The terms of every track are its own; NonCommercial and NoDerivatives tracks are left out, and so is ShareAlike, which conflicts with the licence of the singing data.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json

from nla.paths import FMA

# "common law" is the kind of FMA entry where the composition is in the public domain but the recording is not
BLOCK = ("noncommercial", "non-commercial", "noderiv", "no deriv", "sampling", "fma-limited", "orphan", "download only", "common law", "share")
ALLOW = ("attribution", "cc0", "public domain", "creative commons zero")
PREFIX = {"clips": "fma", "full": "fmafull"}           # part of the id, and the validation split is a hash of the id, so do not change it


def allowed(licence: str) -> bool:
    s = licence.lower()
    return bool(s) and not any(b in s for b in BLOCK) and any(a in s for a in ALLOW)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", choices=["fma_large", "fma_full"], required=True, help="name of the archive, also the top folder inside it")
    ap.add_argument("--name", choices=["clips", "full"], required=True)
    ap.add_argument("--max-minutes", type=float, default=20.0, help="leave out longer whole songs, mostly complete concerts and mixes")
    a = ap.parse_args()
    csv.field_size_limit(1 << 30)
    keep, count = [], collections.Counter()
    with open(FMA / "fma_metadata/tracks.csv", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        top, sub, _ = next(r), next(r), next(r)                 # two header rows and one with "track_id"
        col = {k: i for i, k in enumerate(zip(top, sub))}
        at, length = col["track", "license"], col["track", "duration"]
        for row in r:
            count["all"] += 1
            if allowed(row[at].strip()) and (a.name == "clips" or float(row[length] or 0) <= a.max_minutes * 60):
                keep.append((int(row[0]), row[at].strip())); count[row[at].strip()] += 1
    name = lambda t: f"{t:06d}"[:3] + f"/{t:06d}.mp3"
    (FMA / f"{a.name}_members.txt").write_text("".join(f"{a.zip}/{name(t)}\n" for t, _ in keep), encoding="utf-8")
    (FMA / f"{a.name}_sources.jsonl").write_text("".join(json.dumps({"id": f"{PREFIX[a.name]}/{t:06d}", "src": f"{a.name}/{name(t)}", "license": l}, ensure_ascii=False) + "\n" for t, l in keep), encoding="utf-8")
    print(f"kept {len(keep)} of {count.pop('all')} tracks")
    for l, n in count.most_common():
        print(f"{n:>7}  {l}")


if __name__ == "__main__":
    main()
