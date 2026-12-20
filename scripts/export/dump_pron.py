"""Collect the sources of the phone's pronunciation table: readings of single Chinese characters, the English dictionary, kana and spelling rules, all converted to ZIPA symbol ids; plus test cases.

  python scripts/export/dump_pron.py runs/jobs/pron_src.json
Chinese uses the most common reading of every character without looking at words (E18).
"""
import json
import pathlib
import sys

import pypinyin

from nla import g2p
from nla.zipa import SUB, line_units, vocab

real = pypinyin.pinyin
pypinyin.pinyin = lambda r, **k: [real(c, **k)[0] if real(c, **k) else [""] for c in r]
voc = vocab()
ids = lambda s: [voc[y] for x in s for y in SUB.get(x, x) if y in voc]
zh = {}
for c in range(0x3400, 0xA000):
    p = pypinyin.pinyin(chr(c), style=pypinyin.Style.NORMAL, errors=lambda x: [""] * len(x))[0][0]
    if p and (v := ids(g2p.pinyin_ipa(p))):
        zh[chr(c)] = v
en = {w: v for w in g2p._cmu() if all(x in "abcdefghijklmnopqrstuvwxyz0123456789'" for x in w) and (v := ids("".join(g2p.ARPA[p.rstrip("012")] for p in g2p._cmu()[w][0])))}
cases = [{"lang": s["lang"], "line": [{"t": u["t"], "glue": u["glue"]} for u in l], "ids": line_units(l, s["lang"], voc)}
         for s in json.loads(pathlib.Path("data/testset.json").read_text(encoding="utf-8")) if s["lang"] != "ja" for l in s["lines"]]
odd = "don't rockin' rockin' Ooooh xyzzyqu 24 3am Beyonce's I'll 'cause 'til gonna thightion 你好world行 一 重庆 R&B".split()
for lang in ("en", "zh"):
    for k in range(1, 5):
        for i in range(0, len(odd), k):
            l = [{"t": w, "glue": (i + j) % 3 == 0} for j, w in enumerate(odd[i:i + k])]
            cases.append({"lang": lang, "line": l, "ids": line_units(l, lang, voc)})
for w in odd[:12]:                                        # one word split into several units
    l = [{"t": c, "glue": True} for c in w]; cases.append({"lang": "en", "line": l, "ids": line_units(l, "en", voc)})
pathlib.Path(sys.argv[1]).write_text(json.dumps({"zh": zh, "en": en, "kana": {k: ids(v) for k, v in g2p.KANA.items()}, "small": g2p.SMALL, "spell": [(k, ids(v)) for k, v in g2p.SPELL],
                                                  "vowels": ids("aiɯeo"), "j": ids("j"), "sib": ids("ɕʑ"), "cases": cases}, ensure_ascii=False), encoding="utf-8")
print(len(zh), "Chinese characters", len(en), "English words", len(cases), "test cases", "kana without an id", [k for k, v in g2p.KANA.items() if v and len(ids(v)) < len(v)])
