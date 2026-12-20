"""Align the lyrics of one song: audio + lyrics -> the time of every word, or of every character in Chinese and Japanese.

  python scripts/align_song.py song.flac lyrics.lrc -o song.ttml
  python scripts/align_song.py song.flac lyrics.txt -o song.json --models release/nla-t-v3.pte        # one model only
The lyrics are an LRC file or plain text; times in an LRC only have to be roughly right. Output by suffix: .json, .ttml, or .lrc with a time before every word.
Needs the two models and the pronunciation table of the public release (https://github.com/cwuom/NeriPlayer/releases/tag/lyric-alignment-v3) in release/, and executorch to run .pte files; own checkpoints (.pt) work as well.

Same steps as in the app: guess the language of every line, look up pronunciations, let both models listen, align with the C++ code. Lines in Chinese characters are tried as Mandarin and as Cantonese.
Lines the aligner is not sure about keep only their line time. The app's filters for credits and translations are more thorough than the few rules here.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from html import escape

import numpy as np

from nla import app
from nla.listen import hear, load_audio

CREDIT = re.compile(r"^\s*(作?[词詞曲]|作[词詞曲]家?|编曲|編曲|制作人?|製作人?|混音|录音|lyrics?|lyricist|composer|arranger|producer|written|composed|arranged|produced)(\s*(by|[:：/]).*)$", re.I)
SECTION = re.compile(r"^\s*[\[【(（](verse|pre-?chorus|chorus|bridge|intro|outro|hook|refrain|interlude|instrumental|break|solo)[\s\d:：]*[\])】）]\s*$", re.I)


def read_lyrics(path: pathlib.Path) -> tuple[list[str], np.ndarray | None]:
    text = re.sub(r"<\d+:\d+(?:[.:]\d+)?>", "", path.read_text(encoding="utf-8-sig"))        # drop word times that are already there
    timed = app.drop_translations(app.read_lrc(text))
    lines = timed or [(0.0, l.strip()) for l in text.splitlines()]
    lines = [(t, l) for t, l in lines if app.PIECE.search(l) and not CREDIT.match(l) and not SECTION.match(l)]
    return [l for _, l in lines], np.array([t for t, _ in lines]) if timed else None


def place(table: np.ndarray, texts: list[str], starts: np.ndarray | None, heard: list, cantonese: bool) -> tuple[list[dict], float, int | None]:
    """The aligned lines, how likely this reading is (average log confidence), and the offset found."""
    read = [(i, r) for i, (t, g) in enumerate(zip(texts, app.languages(texts, cantonese))) if (r := app.pronounce(table, t, g))]
    start, end, conf, shown, offset = app.align([[s for *_, s in r] for _, r in read], *heard, starts=None if starts is None else starts[[i for i, _ in read]], asides=[[app.in_brackets(texts[i], a) for a, *_ in r] for i, r in read])
    lines = []
    for (i, r), s, e, c, ok in zip(read, start, end, conf, shown):
        if s[0] < 0:                                                             # not heard anywhere: only the time written in the lyrics is left, if there is one
            at = None if starts is None else round(float(starts[i]) + (offset or 0) / 1000, 3)
            lines.append({"text": texts[i], "start": at, "end": at, "confidence": 0.0, "word_by_word": False, "words": []}); continue
        cut = [0, *[a for a, *_ in r[1:]], len(texts[i])]                        # characters that cannot be read belong to the unit before them
        words = [{"text": texts[i][a:b], "start": round(float(x), 3), "end": round(float(y), 3)} for a, b, x, y in zip(cut, cut[1:], s, e)]
        lines.append({"text": texts[i], "start": words[0]["start"], "end": words[-1]["end"], "confidence": round(float(c), 4), "word_by_word": bool(ok), "words": words})
    return lines, float(np.mean(np.log(np.maximum(conf, 1e-3)))), offset


def to_lrc(lines: list[dict]) -> str:
    t = lambda s: f"{int(s // 60):02d}:{s % 60:05.2f}"
    return "".join(f"[{t(l['start'])}]" + ("".join(f"<{t(w['start'])}>{w['text']}" for w in l["words"]) + f"<{t(l['end'])}>" if l["word_by_word"] else l["text"]) + "\n" for l in lines)


def to_ttml(lines: list[dict]) -> str:
    t = lambda s: f"{int(s // 60):02d}:{s % 60:06.3f}"
    word = lambda w: f'<span begin="{t(w["start"])}" end="{t(w["end"])}">{escape(w["text"].rstrip())}</span>' + " " * (len(w["text"]) - len(w["text"].rstrip()))
    body = "\n".join(f'      <p begin="{t(l["start"])}" end="{t(l["end"])}">{"".join(map(word, l["words"])) if l["word_by_word"] else escape(l["text"])}</p>' for l in lines)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<tt xmlns="http://www.w3.org/ns/ttml">\n  <body>\n    <div>\n{body}\n    </div>\n  </body>\n</tt>\n'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("audio", type=pathlib.Path)
    ap.add_argument("lyrics", type=pathlib.Path)
    ap.add_argument("-o", "--out", type=pathlib.Path, required=True, help=".json, .lrc or .ttml")
    ap.add_argument("--models", nargs="+", default=["release/nla-t-v3.pte", "release/nla-c-v3.pte"], help="one or two, .pte or .pt")
    ap.add_argument("--pron", type=pathlib.Path, default=pathlib.Path("release/nla-pron-v3.bin"))
    ap.add_argument("--device", default="cpu", help="for .pt checkpoints")
    a = ap.parse_args()
    if len(a.models) > 2 or a.out.suffix not in (".json", ".lrc", ".ttml"):
        ap.error("at most two models; the output ends in .json, .lrc or .ttml")
    texts, starts = read_lyrics(a.lyrics)
    if len(texts) < 2:
        ap.error("the lyrics need at least two lines")
    table, x = np.fromfile(a.pron, np.uint8), load_audio(a.audio)
    heard = [hear(m, x, a.device) for m in a.models]
    ways = [place(table, texts, starts, heard, c) for c in ((False, True) if "zh" in app.languages(texts) else (False,))]
    lines, _, offset = max(ways, key=lambda w: w[1])
    placed = [l for l in lines if l["start"] is not None]
    a.out.write_text({".json": lambda: json.dumps({"offset_ms": offset, "lines": lines}, ensure_ascii=False, indent=1), ".lrc": lambda: to_lrc(placed), ".ttml": lambda: to_ttml(placed)}[a.out.suffix](), encoding="utf-8")
    print(f"{sum(l['word_by_word'] for l in lines)} of {len(lines)} lines word by word" + (f", offset {offset} ms" if offset else "") + (", read as Cantonese" if len(ways) > 1 and ways[1][1] > ways[0][1] else "") + (f", {n} lines not found in the audio" if (n := sum(not l["words"] for l in lines)) else ""))


if __name__ == "__main__":
    main()
