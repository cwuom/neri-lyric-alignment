"""Checks of the Python side that need no data: the time axis of the mel spectrogram, the shapes of the model, and whether both aligners recover a path that is known."""
import numpy as np
import torch

from nla.align import ctc_align, fill, hmm_align
from nla.lyrics import pieces
from nla.model import HOP, SR, TIERS, Aligner, Mel
from nla.phones import PHONES, spread, zh_syllable


def test_mel_time_axis():
    mel = Mel()
    for t in (.5, 1.234, 3.0):
        x = torch.zeros(1, 4 * SR); x[0, int(t * SR)] = 1
        k = int(mel(x)[0].mean(0).argmax())
        assert abs((k * HOP + HOP / 2) / SR - t) <= .0055
    assert mel(torch.randn(2, 20 * SR)).shape == (2, 80, 2000)


def test_model_shapes():
    for t in TIERS.values():
        assert Aligner(t).eval()(torch.randn(1, 80, 2000)).shape == (1, 1000, len(PHONES) + 1)
    assert 1.8e6 < sum(p.numel() for p in Aligner(TIERS["T"], ctc=127).parameters()) < 1.9e6


def test_frame_aligner_finds_known_path():
    r, V, err = np.random.default_rng(0), len(PHONES), []
    for _ in range(20):
        lines, truth, seq = [], [], [0] * int(r.integers(5, 400))
        for _ in range(12):
            line, tl = [], []
            for _ in range(int(r.integers(3, 9))):
                if r.random() < .1:
                    seq += [0] * int(r.integers(1, 30))
                u = [int(q) for q in r.choice(np.arange(1, V), int(r.integers(1, 4)), replace=False)]
                tl.append(len(seq))
                for q in u:
                    seq += [q] * int(r.integers(1, 25))
                line.append(u)
            lines.append(line); truth.append(tl)
            if r.random() < .5:
                seq += [0] * int(r.integers(0, 200))
            if r.random() < .3:                       # vocals that are not in the lyrics
                for q in r.integers(1, V, 12):
                    seq += [int(q)] * int(r.integers(3, 12))
        seq = np.array(seq)
        logit = r.normal(0, 1.0, (len(seq), V)); logit[np.arange(len(seq)), seq] += 5
        lp = logit - np.log(np.exp(logit).sum(1, keepdims=True))
        got = fill(hmm_align(lp.astype(np.float32), lines))
        err += list(np.abs(np.array([a for l in got for a in l]) - np.array([a for l in truth for a in l])))
    assert np.mean(np.array(err) <= 2) > .97


def test_ctc_aligner():
    seq = [0, 0, 3, 0, 0, 5, 0, 0, 0, 7, 7, 0, 9, 0]
    lp = np.full((len(seq), 12), -8.0, np.float32); lp[np.arange(len(seq)), seq] = 0
    assert [[a[0] for a in l] for l in ctc_align(lp, [[[3], [5]], [[7, 9]]])] == [[2, 5], [9]]


def test_phones_fill_a_syllable():
    s = spread(zh_syllable("zhuang"), 1.0, .8)
    assert abs(s[-1][2] - 1.8) < 1e-9 and all(a[2] == b[1] for a, b in zip(s, s[1:]))


def test_pieces():
    assert [p["t"] for p in pieces("しゃ Hello, 世界")] == ["しゃ", "Hello", "世", "界"]
