"""Mark rock, metal and punk among the accompaniments of the real songs in song_rock.npy: one value per entry of song.json, 1 is rock, 2 is the noisier kind (punk, metal, hardcore and so on).

  python scripts/data/fma_rock.py            # reads and writes NLA_PACK
The genres are FMA's own labels. They supply the loud accompaniment for the second model (E86).
"""
import collections
import csv
import json

import numpy as np

from nla.paths import FMA, PACK

META = FMA / "fma_metadata"
LOUD = ("punk", "metal", "hardcore", "grind", "thrash", "noise-rock", "garage", "grunge", "industrial", "loud-rock", "sludge", "goth")
ROCK = 12

csv.field_size_limit(2 ** 31 - 1)
with open(META / "genres.csv", encoding="utf-8", newline="") as f:
    names = {int(r["genre_id"]): r["title"] for r in csv.DictReader(f)}
loud = {k for k, t in names.items() if any(w in t.lower() for w in LOUD)}
with open(META / "tracks.csv", encoding="utf-8", newline="") as f:
    r = csv.reader(f); a, b = next(r), next(r); next(r); at = list(zip(a, b)).index(("track", "genres_all"))
    tags = {int(x[0]): set(json.loads(x[at] or "[]")) for x in r}
songs = json.loads((PACK / "song.json").read_text(encoding="utf-8"))
mark = np.array([2 if (q := tags[int(e["id"].split("/")[1])]) & loud else int(ROCK in q) for e in songs], np.int8)
np.save(PACK / "song_rock.npy", mark)
print("counted as noisier: ", sorted(names[k] for k in loud))
for k, n in enumerate(("other", "rock", "noisier")):
    m = [e for e, x in zip(songs, mark) if x == k and e["split"] == "train"]
    print(n, len({e["id"] for e in m}), "songs", len(m), "segments", round(sum(e["n"] for e in m) / 57.6e6, 1), "hours", dict(collections.Counter(e["kind"] for e in m)))
