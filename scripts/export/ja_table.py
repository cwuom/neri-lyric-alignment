"""Extract a small Japanese reading table from UniDic's compiled dictionary: "a run of kanji + the following one or two kana -> the reading of that run".

  python scripts/export/ja_table.py sys.dic ja_ref.json
Full tokenisation (fugashi + unidic-lite) is the standard; it shows how many runs of kanji are read differently at various table sizes.
On the phone: split a run of kanji by word frequency into pieces found in the table; the last piece looks at the following kana and takes the longest match.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import pathlib
import re
import struct
import sys
import time
import zlib

import numpy as np

HAN = r"\u3400-\u9fff々〆ヶ"
RUN = re.compile(f"[{HAN}]+")
KATA = {chr(c): chr(c + 96) for c in range(ord("ぁ"), ord("ゖ") + 1)}
kata = lambda s: "".join(KATA.get(c, c) for c in s)


def words(path: pathlib.Path):
    """MeCab's sys.dic: 72-byte header, double-array trie, tokens, features. Yields (surface, features, cost) one by one."""
    b = path.read_bytes()
    _, _, _, _, _, _, dsize, tsize, fsize, _ = struct.unpack("<10I", b[:40])
    da = np.frombuffer(b, np.dtype([("base", "<i4"), ("check", "<u4")]), dsize // 8, 72)
    tok = np.frombuffer(b, np.dtype([("l", "<u2"), ("r", "<u2"), ("pos", "<u2"), ("cost", "<i2"), ("feat", "<u4"), ("comp", "<u4")]), tsize // 16, 72 + dsize)
    feat = b[72 + dsize + tsize:72 + dsize + tsize + fsize]
    base, check = da["base"].astype(np.int64), da["check"].astype(np.int64)
    # walk up from the end of every word: the parent's base equals the child's check, the byte equals position - check - 1
    inv = np.full(len(base) + 1, -1, np.int64)
    ok = np.flatnonzero((base > 0) & (base < len(base)))
    ok = ok[(check[ok] > 0) | (ok == 0)]
    inv[base[ok]] = ok
    end = np.flatnonzero((check == np.arange(len(base))) & (base < 0))
    cur, rows = inv[check[end]], []
    for _ in range(60):
        rows.append(np.where(cur > 0, cur - check[cur] - 1, -1))
        cur = np.where(cur > 0, inv[check[cur]], 0)
        if not (cur > 0).any():
            break
    rows = np.array(rows).T
    for r, v in zip(rows, -base[end] - 1):
        s = bytes(int(x) for x in r[r >= 0][::-1]).decode("utf-8", "ignore")
        if not RUN.search(s) or len(s) > 10:
            continue
        for t in tok[v >> 8:(v >> 8) + (v & 255)]:
            o = int(t["feat"]); f = feat[o:feat.index(b"\0", o)].decode("utf-8")
            f = next(csv.reader([f])) if '"' in f else f.split(",")
            if len(f) > 17 and f[17] != "*":
                yield s, f, int(t["cost"])


def split(s: str, read: str) -> list[tuple[str, str, str]] | None:
    """Assign the reading to each run of kanji: (kanji, following kana, reading)."""
    parts = re.findall(f"[{HAN}]+|[^{HAN}]+", s)
    m = re.fullmatch("".join("(.+?)" if RUN.match(q) else re.escape(kata(q)) for q in parts), read)
    if not m:
        return None
    out, g = [], 1
    for i, q in enumerate(parts):
        if RUN.match(q):
            out.append((q, parts[i + 1] if i + 1 < len(parts) else "", m[g])); g += 1
    return out


COMMON = 8.0                               # words up to this cost count as common
PARTICLES = "のをにはでもがへとだ"           # particles that often follow nouns. Before them, the second half of a compound still uses the suffix reading


class Table:
    def __init__(self, entries: dict[tuple[str, str], tuple[str, float]]) -> None:
        self.e = entries
        self.n = max(len(k[0]) for k in entries)

    def last(self, run: str, after: str, inner: bool = False):
        # Second half of a compound: 冷蔵 + 庫(コ) の. When both following kana match it is a verb instead, 百円 + 落(オ)とせ, which does not count
        if inner and (run, "^") in self.e and (not after or after[0] in PARTICLES and (len(after) < 2 or (run, after[:2]) not in self.e)):
            return self.e[run, "^"]
        return next((self.e[run, after[:k]] for k in (2, 1, 0) if (k == 0 or len(after) >= k) and (run, after[:k]) in self.e), None)

    def read(self, run: str, after: str) -> list[tuple[str, str]]:
        """Returns [(kanji, reading)]. Characters that are not found get an empty reading."""
        best: list = [(0.0, [])] + [None] * len(run)
        for j in range(1, len(run) + 1):
            for i in range(max(0, j - self.n), j):
                hit = self.last(run[i:j], after if j == len(run) else "", i > 0)
                c = hit[1] if hit else 30.0 if j == i + 1 else None
                if c is not None and best[i] and (best[j] is None or best[i][0] + c < best[j][0]):
                    best[j] = (best[i][0] + c, best[i][1] + [(run[i:j], hit[0] if hit else "")])
        return best[-1][1]


# kana that commonly follow inflected forms. The 来 in 来ない and in 来た is read differently, which the dictionary entry alone cannot tell
NEXT = {"未然形-一般": "なずぬらさよ", "未然形-サ": "れせ", "連用形-一般": "てたまつそ", "連用形-促音便": "てた", "連用形-撥音便": "でだ", "連用形-イ音便": "てたでだ", "仮定形-一般": "ば", "意志推量形": "うよ",
        "語幹-一般": "さそげすめみ"}                        # 速さ, 速そう, 速げ, 速すぎ, 速め

# where the most frequent dictionary reading is often not the one sung. Every entry is backed by the vocals of real RWC songs or is a fixed expression
# key: kanji, value: {following kana: reading}, "" is everything else; "^" (second half of a compound) is left alone. An entry with "" replaces all other kana keys; without it only the ones written here change
NANI, ITSU = dict.fromkeys(["も", "か", "が", "を", "に", "よ", "や", "さ", "し", "ひ", "ゆ", "は", "せ", "ひと"], "ナニ"), dict.fromkeys(["も", "か", "ま", "で", "の", "し", "だ", "よ"], "イツ")
FIX = {
    "私": {"": "ワタシ"}, "何": {"": "ナン", **NANI}, "何時": {"": "ナンジ", "^": "ナンジ", **ITSU}, "時": {"": "トキ"}, "側": {"": "ソバ"}, "角": {"": "カド"}, "他": {"": "ホカ"},
    "明日": {"": "アシタ"}, "一度": {"": "イチド"}, "上手": {"": "ジョウズ", "く": "ウマ", "い": "ウマ", "か": "ウマ"}, "欠片": {"": "カケラ"}, "額": {"": "ヒタイ"}, "歩": {"^": "ホ"}, "後": {"^": "ゴ"}, "達": {"": "タチ", "^": "タチ"},
    "包": {"": "ツツ"}, "守": {"": "マモ"}, "汗": {"": "アセ"}, "同": {"じ": "オナ"}, "屋": {"": "ヤ", "^": "ヤ"}, "車": {"^": "シャ"}, "枚": {"": "マイ", "^": "マイ"}, "見方": {"": "ミカタ"},
    "一日": {"": "イチニチ"}, "一枚": {"": "イチマイ"}, "一晩": {"": "ヒトバン"}, "何人": {"": "ナンニン"}, "夜": {"さ": "ヨル"},
    "年": {"": "ネン", "を": "トシ", "が": "トシ"}, "間": {"": "マ", "に": "アイダ", "にあ": "マ", "にか": "マ", "にも": "マ", "を": "アイダ", "は": "アイダ", "も": "アイダ", "ず": "アイダ"},
    **{m + "月": {"": r + "ガツ"} for m, r in zip("一二三四五六七八九十", "イチ ニ サン シ ゴ ロク シチ ハチ ク ジュウ".split())}, "今年": {"": "コトシ"}, "昨夜": {"": "ユウベ"}, "僕等": {"": "ボクラ"}, "君等": {"": "キミラ"},
    "俺等": {"": "オレラ"},
}


def counted() -> dict:
    """fixed readings of number plus counter (E83). The dictionary splits them: 百人 ヒャクヒト, 二日 ニヒ, 四時 シジ. 一時 and 十分 have other common readings and are left open"""
    plain = dict(zip("一二三四五六七八九十百千", "イチ ニ サン ヨン ゴ ロク ナナ ハチ キュウ ジュウ ヒャク セン".split())); short = {"一": "イッ", "六": "ロッ", "八": "ハッ", "十": "ジュッ", "百": "ヒャッ"}
    regular = {"人": "ニン", "日": "ニチ", "時": "ジ", "秒": "ビョウ", "歳": "サイ", "才": "サイ", "個": "コ", "回": "カイ", "歩": "ホ", "本": "ホン", "分": "フン", "畳": "ジョウ", "年": "ネン", "枚": "マイ", "番": "バン", "階": "カイ"}
    out = {n + c: r + k for c, k in regular.items() for n, r in plain.items()}
    for c, k in {"個": "コ", "回": "カイ", "階": "カイ", "歩": "ポ", "本": "ポン", "分": "プン", "歳": "サイ", "才": "サイ"}.items():
        out |= {n + c: r + k for n, r in short.items() if not (c in "歳才" and n in "六百")}
    out |= dict(zip("一日 二日 三日 四日 五日 六日 七日 八日 九日 十日".split(), "イチニチ フツカ ミッカ ヨッカ イツカ ムイカ ナノカ ヨウカ ココノカ トオカ".split()))
    out |= {"一人": "ヒトリ", "二人": "フタリ", "四人": "ヨニン", "七人": "シチニン", "四時": "ヨジ", "七時": "シチジ", "九時": "クジ", "三歩": "サンポ", "三本": "サンボン", "千本": "センボン", "三分": "サンプン", "四分": "ヨンプン", "四畳": "ヨジョウ", "四年": "ヨネン", "二十日": "ハツカ", "二十歳": "ハタチ"}
    out |= {"十" + n: "ジュウ" + r for n, r in plain.items() if n not in "十百千"}                      # 十三 is the personal name ジュウゾウ in the dictionary
    out |= {k + "間": v + "カン" for k, v in out.items() if k[-1] in "分秒日年"}
    return {k: {"": v} for k, v in out.items() if k not in ("一時", "十分", "百分", "千分", "一日間")}


FIX |= counted()


def build(items: list, max_cost: int) -> Table:
    """max_cost: only take words up to this cost. Every (kanji, kana) keeps the reading with the highest total frequency."""
    votes = collections.defaultdict(lambda: collections.defaultdict(float))
    for word, parts, f, cost in items:
        if cost > max_cost:
            continue
        w = math.exp(-cost / 1500) * (.1 if f[0] in ("接尾辞", "接頭辞") else .02 if f[0] in ("記号", "補助記号") else 1)
        if f[4].startswith("文語"):                         # classical inflections are rare in lyrics
            w *= .05
        if f[1] == "固有名詞":
            w *= .3
        if "濁音形" in f[14]:                               # voiced initials only occur in the second half of a compound and must not be used for a run on its own
            w *= .02
        # only word-initial kanji vote: the 心 of オトメ心 and 遊び心 is read ゴコロ, but not on its own
        for q, (run, after, read) in enumerate(parts[:1] if RUN.match(word) else ()):
            if len(parts) == 1 and len(after) < 2 and f[5] in NEXT:
                for c in NEXT[f[5]]:
                    # except for the サ row (出して), the plain continuative form of a godan verb is not followed by て or た (降りて can only be 降りる)
                    if not (c in "てた" and f[5] == "連用形-一般" and f[4].startswith("五段") and f[4] != "五段-サ行"):
                        votes[run, after + c][read] += w
            if not after:
                # away from the beginning, prefer the suffix reading: 自転 + 車(シャ). Marked with "^" in the key
                votes[run, "^"][read] += w * (10 if f[0] == "接尾辞" else .3)
                if f[0] in ("名詞", "代名詞", "副詞", "形状詞"):    # a particle is what follows most often, and it has to compete with words like 海の原
                    for c in "のがをにへともはでやかなだよね":    # no さ: the さ of 速さ and 流される is not a particle
                        votes[run, c][read] += w
            for k in {0, *range(1, min(2, len(after)) + 1)} if after else (0,):
                # words followed by kana also vote for "ignoring the kana", but only a little, so that verb readings do not beat nouns
                votes[run, after[:k]][read] += w * (.02 if after and k == 0 else .05 if len(after) > k else 1)
    e = {}
    for k, v in votes.items():
        r = max(v, key=v.get); e[k] = (r, -math.log(v[r]) + 4.0)
    for run, reads in FIX.items():
        cost = min([c for (r, a), (_, c) in e.items() if r == run and a != "^"], default=6.0)
        for k in [k for k in e if k[0] == run and (k[1] != "^" if "" in reads else k[1] != "" and k[1].startswith(tuple(reads)))]:
            del e[k]
        e |= {(run, a): (r, cost) for a, r in reads.items()}
    follow = collections.defaultdict(set)                   # for every kanji, which following kana change the reading
    for run, after in e:
        if len(run) == 1 and after not in ("", "^"):
            follow[run].add(after)
    e0, t = dict(e), Table(e)
    for run, after in sorted(e, key=lambda k: (-len(k[0]), -len(k[1]))):     # remove what is redundant: when a shorter key gives the same reading, the longer one is not stored
        if after == "^":
            if (run, "") in e and e[run, ""][0] == e[run, after][0]:
                del t.e[run, after]
        elif after or len(run) > 1:
            old = t.e.pop((run, after))
            if "".join(r for _, r in t.read(run, after)) != old[0]:
                t.e[run, after] = old
            elif not after and old[1] < COMMON:
                # a noun stays itself whatever kana follows: 自分らしい must not be misread because of 分(ワカ)ら. Store the whole word only before kana that would cause a misreading;
                # otherwise keep splitting: the reading of a whole word is divided by morae and 両手 would become リョ, ウテ, while the split gives リョウ, テ
                for a in sorted(follow[run[-1]], key=len):    # store single-kana keys first; most two-kana keys are then unnecessary
                    if (run, a[0]) not in e0 and (run, a) not in e0 and "".join(r for _, r in t.read(run, a)) != old[0]:
                        t.e[run, a] = old
    while True:                                             # removing short keys may make a longer word removed earlier wrong again; add it back until nothing changes
        back = {k: v for k, v in e0.items() if k not in t.e and k[1] != "^" and "".join(r for _, r in t.read(*k)) != v[0]}
        if not back:
            return t
        t.e.update(back)


def size(t: Table) -> tuple[int, int]:
    """(raw bytes, compressed bytes): 2 bytes per kanji, 1 byte each per kana and reading, 1 byte length, 1 byte weight. Sorted by key, stored by column."""
    ks = sorted(t.e)
    col = [bytes(len(k[0]) * 16 + len(k[1]) for k in ks), "".join(k[0] for k in ks).encode("utf-16-le"), bytes(ord(c) & 255 for k in ks for c in k[1]),
           bytes(len(t.e[k][0]) for k in ks), bytes(ord(c) & 255 for k in ks for c in t.e[k][0]), bytes(min(255, max(0, int(t.e[k][1] * 8))) for k in ks)]
    return sum(map(len, col)), sum(len(zlib.compress(c, 9)) for c in col)


def main() -> None:
    t0 = time.perf_counter()
    items, seen = [], 0
    for s, f, cost in words(pathlib.Path(sys.argv[1])):
        seen += 1
        if re.fullmatch(f"[{HAN}ぁ-ゖァ-ヺー]+", s) and (p := split(s, f[17])):
            items.append((s, p, f, cost))
    print(f"entries with kanji {seen}, reading can be split {len(items)}, {time.perf_counter() - t0:.0f} seconds", flush=True)
    ref = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
    runs = []
    for x in ref:
        for m in RUN.finditer(x["text"]):
            after = re.match("[ぁ-ゖ]*", x["text"][m.end():])[0]
            runs.append((m.group(), after, "".join(x["kana"][m.start():m.end()]), x["text"]))
    print(f"lyrics {len(ref)} lines, {len(runs)} runs of kanji, {sum(len(r[0]) for r in runs)} kanji")
    for mc in (7000, 9000, 10000, 32767):
        t = build(items, mc)
        bad = [(r, a, w, "".join(y for _, y in t.read(r, a)), l) for r, a, w, l in runs]
        miss = sum(not y for *_, y, _ in bad); bad = [b for b in bad if b[2] != b[3]]
        raw, z = size(t)
        print(f"maximum cost {mc}: {len(t.e)} entries, {raw / 1e6:.2f} MB, compressed {z / 1e6:.2f} MB; read differently {len(bad) / len(runs):.1%} (by characters {sum(len(b[0]) for b in bad) / sum(len(r[0]) for r in runs):.1%}), not found {miss / len(runs):.1%}", flush=True)
    c = collections.Counter((r, a[:2], w, g) for r, a, w, g, _ in bad)
    print("differences (kanji, following kana, reading by tokenisation, reading in the table, count):", "; ".join(f"{r}|{a} {w}/{g} {n}" for (r, a, w, g), n in c.most_common(70)))


if __name__ == "__main__":
    main()
