"""The C++ aligner of the app (native/), called from Python: pronunciations, whole-song alignment with one or two models, mel spectrogram.

The library is compiled on first use with a C++17 compiler (set CXX to choose one) and kept in build/ until a source file changes.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import pathlib
import re
import subprocess

import numpy as np

NATIVE = pathlib.Path(__file__).resolve().parents[1] / "native"
NONE = -1000000                                        # "no offset found" in the C interface
LANGUAGES = {"zh": 0, "en": 1, "ja": 2, "yue": 3}

HAN, KANA = r"\u3400-\u9fff々〆", r"\u3041-\u3096\u30a1-\u30faー"
PIECE = re.compile(rf"[A-Za-z0-9'’\u00c0-\u024f]+|[{HAN}{KANA}]")
SMALL = "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵー"


def build(native: pathlib.Path = NATIVE, flags: tuple[str, ...] = ()) -> ctypes.CDLL:
    files = [NATIVE / "shim.cc", *sorted((native / "lyricalign").glob("*.cpp")), native / "vocalsep/neri_vocalsep_fft.cpp"]
    key = hashlib.sha256(repr(flags).encode())
    for f in [*files, *sorted(native.rglob("*.h"))]:
        key.update(f.read_bytes())
    out = NATIVE.parent / f"build/nla-{key.hexdigest()[:16]}.so"
    if not out.exists():
        out.parent.mkdir(exist_ok=True); part = out.with_suffix(f".{os.getpid()}")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC", *flags, f"-I{native}", *map(str, files), "-o", str(part)], check=True)
        part.replace(out)
    return ctypes.CDLL(str(out))


@functools.cache
def library() -> ctypes.CDLL:
    return build()


_ints = lambda v: np.ascontiguousarray(v, np.int32)
_floats = lambda v: None if v is None else np.ascontiguousarray(v, np.float32)
_ptr = lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p)


# ---- lyrics

def read_lrc(text: str) -> list[tuple[float, str]]:
    """Lines of an LRC file as (second, text), in order of time."""
    out = []
    for l in text.splitlines():
        m = re.match(r"((?:\[\d+:\d+(?:[.:]\d+)?\])+)(.*)", l.strip())
        if m and m[2].strip():
            out += [(int(t[0]) * 60 + float(t[1].replace(":", ".")), m[2].strip()) for t in re.findall(r"\[(\d+):(\d+(?:[.:]\d+)?)\]", m[1])]
    return sorted(out, key=lambda x: x[0])


def drop_translations(lines: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """A second line with the same time as the one before it is a translation."""
    return [x for i, x in enumerate(lines) if i == 0 or lines[i - 1][0] != x[0]]


def languages(texts: list[str], cantonese: bool = False) -> list[str]:
    """The language of every line. In a song with enough kana, lines with only kanji are read as Japanese too. Mandarin and Cantonese look the same in writing, so Cantonese has to be asked for."""
    east = [x for x in texts if re.search(f"[{HAN}{KANA}]", x)]; kana = [x for x in east if re.search(f"[{KANA}]", x)]
    han = "ja" if kana and len(kana) >= .2 * len(east) else "yue" if cantonese else "zh"
    return ["ja" if re.search(f"[{KANA}]", s) else han if re.search(f"[{HAN}]", s) else "en" for s in texts]


def units_of(text: str) -> list[int]:
    """Where every unit of a line ends: one character, one kana with the small kana after it, or one word."""
    starts, end = [], -1
    for m in PIECE.finditer(text):
        if not (starts and m[0] in SMALL and m.start() == end):
            starts.append(m.start())
        end = m.end()
    return starts[1:] + [len(text)]


def in_brackets(text: str, at: int) -> bool:
    """Words in round brackets are often backing vocals that cannot be heard, so the aligner may skip them."""
    return any(m.start() <= at < m.end() for m in re.finditer(r"[(（][^()（）]*[)）]", text))


def pronounce(table: np.ndarray, text: str, lang: str, lib=None) -> list[tuple[int, str, list[int]]]:
    """Every unit that can be read: (position in the line, text, symbols). table: the content of nla-pron-*.bin as uint8."""
    ends = units_of(text); buf = np.zeros(4096, np.int32); raw = np.frombuffer(text.encode("utf-16-le"), np.uint16).copy()
    n = (lib or library()).app_pron(_ptr(table), ctypes.c_size_t(len(table)), _ptr(raw), len(raw), _ptr(_ints(ends)), len(ends), LANGUAGES[lang], _ptr(buf))
    if n < 0:
        raise ValueError("the pronunciation table is damaged")
    out, i, a = [], 0, 0
    for e in ends:
        out.append((a, text[a:e], buf[i + 1:i + 1 + buf[i]].tolist())); i += 1 + int(buf[i]); a = e
    assert i == n
    return [x for x in out if x[2]]


# ---- alignment

def align(units: list[list[list[int]]], first: tuple[np.ndarray, np.ndarray | None], second: tuple[np.ndarray, np.ndarray | None] | None = None, starts: np.ndarray | None = None, asides: list[list[bool]] | None = None, lib=None):
    """Align a whole song. first and second: (log probabilities [frames, symbols], log odds of someone singing [frames] or None) of one or two models; starts: line times of the lyrics in seconds; asides: per unit, whether it may be skipped when it cannot be heard (words in brackets).

    Returns per line the start and end seconds of every unit, the confidence, whether the line is accurate enough to be shown word by word, and the offset found in milliseconds (None without one).
    """
    lib = lib or library()
    ph = _ints([p for l in units for u in l for p in u]); ue, le = _ints(np.cumsum([len(u) for l in units for u in l])), _ints(np.cumsum([len(l) for l in units]))
    s, e, c, shown, off = np.zeros(len(ue), np.int32), np.zeros(len(ue), np.int32), np.zeros(len(le), np.float32), np.zeros(len(le), np.int32), np.zeros(1, np.int32)
    a, va = map(_floats, first); st = None if starts is None else _ints(np.round(np.asarray(starts) * 1000))
    given = (_ptr(ph), len(ph), _ptr(ue), len(ue), _ptr(le), len(le), _ptr(st)); found = (_ptr(s), _ptr(e), _ptr(c), _ptr(shown), _ptr(off))
    if asides is not None:                             # applies to the next alignment on this thread only
        flags = np.array([x for l in asides for x in l], np.uint8); lib.app_asides(_ptr(flags), len(flags))
    if second is None:
        lib.app_align(_ptr(a), len(a), a.shape[1], *given, _ptr(va), *found)
    else:
        b, vb = map(_floats, second)
        lib.app_align_twice(_ptr(a), _ptr(b), len(a), a.shape[1], *given, _ptr(va), _ptr(vb), *found)
    cut = list(zip(np.concatenate([[0], le[:-1]]), le))
    return [s[i:j] / 1000 for i, j in cut], [e[i:j] / 1000 for i, j in cut], c, shown > 0, None if off[0] == NONE else int(off[0])
