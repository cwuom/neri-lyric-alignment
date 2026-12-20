"""The C++ code of the app against the Python reference. Needs a C++17 compiler; the pronunciation test also needs the table of the public release in release/."""
import pathlib

import numpy as np
import pytest
import torch

from nla import app
from nla.align import ctc_align
from nla.model import SR, Mel

ptr = app._ptr


@pytest.mark.parametrize("rate", [16000, 22050, 37800, 44100, 48000, 96000, 192000])
def test_mel_matches_python(rate):
    C, r, t = app.library(), np.random.default_rng(0), np.arange(int(37.3 * rate)) / rate
    x = (.3 * np.sin(2 * np.pi * (80 * t + 100 * t ** 2)) * (t < 30) + r.normal(0, .02, len(t)) + .2 * (np.arange(len(t)) % (rate // 3) == 0)).astype(np.float32)
    a, b = np.zeros((2, int(len(x) * SR / rate) + 8), np.float32)
    n = C.app_resample(ptr(x), len(x), rate, 4096, ptr(a))
    assert C.app_resample(ptr(x), len(x), rate, 333, ptr(b)) == n and np.array_equal(a, b), "the block size must not change the result"
    y = a[:n] * (.1 / (np.sqrt(np.mean(a[:n] ** 2)) + 1e-6))
    for i in range(3):
        pad = np.pad(y, (2 * SR, 60 * SR))[i * 16 * SR:(i * 16 + 20) * SR]
        want = Mel()(torch.from_numpy(pad.astype(np.float32))[None])[0].numpy()
        got, count = np.zeros((80, 2000), np.float32), np.zeros(1, np.int64)
        assert C.app_mel(ptr(x), len(x), rate, 4096, i, ptr(got), ptr(count)) == 3 and count[0] == n
        # the reference pads with zeros outside the window while the streaming version sees the real sound: the first and last two frames differ, in the context part only
        assert np.abs(got - want)[:, 2:-2].max() < 5e-3


def song(seed: int, lines: int = 12):
    """Made-up frame scores of a song: (log probabilities, units per line, start frame of every unit)."""
    r = np.random.default_rng(seed); seq, units, at = [0] * 100, [], []
    for _ in range(lines):
        line, t = [], []
        for _ in range(int(r.integers(4, 9))):
            u = [int(q) for q in r.choice(np.arange(3, 127), int(r.integers(1, 4)), replace=False)]
            t.append(len(seq))
            for q in u:
                seq += [q] + [0] * int(r.integers(2, 12))
            line.append(u)
        units.append(line); at.append(t); seq += [0] * int(r.integers(10, 150))
    logit = r.normal(0, .5, (len(seq), 127)); logit[np.arange(len(seq)), seq] += 9
    return (logit - np.log(np.exp(logit).sum(1, keepdims=True))).astype(np.float32), units, at


@pytest.mark.parametrize("seed", range(5))
def test_whole_song_matches_python(seed):
    lp, units, at = song(seed)
    start, end, _, shown, _ = app.align(units, (lp, None))
    want = [[q[0] / 50 for q in l] for l in ctc_align(lp, units)]
    assert np.allclose(np.concatenate(start), np.concatenate(want))
    assert np.allclose(np.concatenate(start), np.concatenate(at) / 50, atol=.021) and shown.all()
    assert all((e > s).all() for s, e in zip(start, end))


def test_offset_is_found():
    lp, units, at = song(9); given = np.array([l[0] / 50 for l in at])
    start, *_, offset = app.align(units, (lp, None), starts=given + 2)
    assert abs(offset + 2000) <= 100 and np.allclose([s[0] for s in start], given, atol=.05)


def test_two_models_disagree():
    """Lines the second model did not hear are not shown word by word."""
    lp, units, at = song(4); other = lp.copy()
    a, b = at[6][0] - 5, at[8][0] - 5
    other[a:b] = np.roll(lp, 700, axis=0)[a:b]
    shown = app.align(units, (lp, None), (other, None))[3]
    assert shown[:5].all() and shown[9:].all() and not shown[6:8].all()


def test_lyrics():
    lines = app.read_lrc("[ti:x]\n[00:12.50][01:00.00]again\n[00:10.00]first\n[00:10.00]translation\n")
    assert app.drop_translations(lines) == [(10.0, "first"), (12.5, "again"), (60.0, "again")]
    assert app.languages(["きみの名", "世界", "hello"]) == ["ja", "ja", "en"] and app.languages(["世界"], cantonese=True) == ["yue"]
    assert [x for x in app.units_of("しゃ Hello, 世界")] == [3, 10, 11, 12]
    assert app.in_brackets("stay (stay)", 6) and not app.in_brackets("stay (stay)", 0)


TABLE = pathlib.Path(__file__).resolve().parents[1] / "release/nla-pron-v3.bin"


@pytest.mark.skipif(not TABLE.exists(), reason="download nla-pron-v3.bin from the public release into release/")
def test_pronunciation_table():
    table = np.fromfile(TABLE, np.uint8)
    read = lambda text, lang: app.pronounce(table, text, lang)
    assert [t for _, t, _ in read("你好 world", "zh")] == ["你", "好 ", "world"]
    assert read("你好", "zh")[0][2] != read("你好", "yue")[0][2]
    assert read("3回", "ja")[0][2] == read("さん回", "ja")[0][2] + read("さん回", "ja")[1][2]        # numbers are read out
    with pytest.raises(ValueError):
        app.pronounce(table[:1000], "你", "zh")
