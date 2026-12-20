"""Turn lyrics written by a language model (lyr/*.json) into the list for gen_ace.py: section marks in English, length by the number of lines.

  python scripts/data/ace_list.py <lyrics folder> <output.jsonl>
"""
import collections
import json
import pathlib
import random
import re
import sys

src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
# how often each text is sung with a different random seed. In a trial of 16 songs about sixty percent of the rap lines were sung in full, about half of the slurred ones, and only twenty to thirty percent of the Chinese and English electronic songs, which mostly hum
TIMES = {"rap": 3, "slurred": 2, "shouted": 3, "electronic": 1}
PER = {"rap": 3.0, "electronic": 5.4, "slurred": 5.2, "shouted": 4.2}         # seconds per line; lines get lost when there is too little time
CHORUS = re.compile(r"chorus|hook|drop|副歌|サビ|フック|ドロップ|ホック|高潮", re.I)
BRIDGE = re.compile(r"bridge|桥|橋|ブリッジ|breakdown|Cメロ|大サビ前", re.I)
PRE = re.compile(r"pre-?chorus|build|导歌|導歌|預|预副|Bメロ", re.I)
SOUND = {"electronic": [", vocoder robotic vocals", ", heavily auto-tuned pitched-up vocals", ", clean lead vocal with big reverb", ", chopped vocal stutters between the lines", "", ""],
         "slurred": [", mumbled slurred lazy articulation", ", drowsy whispered vocal, swallowed consonants", ", mumble rap, heavy auto-tune", ""],
         "shouted": [", screamed harsh vocals", ", raspy shouted vocals over loud distorted guitars", ", gang shouts"],
         "rap": [", fast dense delivery", ", double-time flow", ", aggressive delivery", ", laid-back flow, vocals low in the mix", ""]}


def tags(text: str) -> tuple[str, int]:
    out, v, lines = [], 0, 0
    for l in text.splitlines():
        l = l.strip()
        if re.fullmatch(r"[\[【].*[\]】]", l):
            if PRE.search(l):
                l = "[Pre-Chorus]"
            elif CHORUS.search(l):
                l = "[Chorus]"
            elif BRIDGE.search(l):
                l = "[Bridge]"
            elif re.search(r"outro|尾|アウトロ|結尾", l, re.I):
                l = "[Outro]"
            elif re.search(r"intro|前奏|イントロ", l, re.I):
                l = "[Intro]"
            else:
                v += 1; l = f"[Verse {v}]"
            out += [""] if out else []
        elif l:
            l = re.sub(r"[(（\[【].*?[)）\]】]", "", l).strip(); lines += 1
        if l:
            out.append(l)
    return "\n".join(out).strip(), lines


rows, r = [], random.Random(11)
for f in sorted(src.glob("*.json")):
    for s in json.loads(f.read_text()):
        text, n = tags(s["lyrics"])
        sec = min(240, max(60, round((n * PER[s["kind"]] + 24) / 20) * 20))
        for k in range(TIMES[s["kind"]]):
            rows.append({"name": f"{s['id']}_{k}", "caption": s["caption"].strip().rstrip(".") + r.choice(SOUND[s["kind"]]), "bpm": int(s["bpm"]), "lyrics": text, "lang": s["lang"], "kind": s["kind"],
                         "seconds": sec, "seed": r.randrange(2 ** 31)})
# two songs per batch, and a batch needs equal lengths; batches are shuffled so that stopping early still leaves all kinds
by = collections.defaultdict(list)
for s in rows:
    by[s["seconds"]].append(s)
pairs = []
for v in by.values():
    r.shuffle(v); pairs += [v[i:i + 2] for i in range(0, len(v), 2)]
r.shuffle(pairs)                                          # rotate through languages and kinds, so the proportions hold when stopped early
dst.write_text("".join(json.dumps(s | {"order": i}, ensure_ascii=False) + "\n" for i, p in enumerate(pairs) for s in p))
print(len(rows), "songs", round(sum(s["seconds"] for s in rows) / 3600, 1), "hours", dict(collections.Counter((s["lang"], s["kind"]) for s in rows)), dict(collections.Counter(s["seconds"] for s in rows)))
