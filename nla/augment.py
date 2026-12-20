"""Changes made to the sound during training, on whole batches and on the GPU. None of them moves anything in time, so the labels stay valid."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .const import SR


def reverb(v: torch.Tensor, g: torch.Generator, dry: torch.Tensor) -> torch.Tensor:
    """Add reverb made of exponentially decaying noise to part of the vocals, so that a-cappella recordings sound like vocals in a finished song."""
    b, n = v.shape
    L = 8192 * 2
    t = torch.arange(L, device=v.device) / SR
    rt = torch.rand(b, 1, device=v.device, generator=g) * 1.2 + .2
    ir = torch.randn(b, L, device=v.device, generator=g) * torch.exp(-6.9 * t / rt)
    ir[:, :int(.004 * SR)] = 0
    ir = ir / ir.norm(dim=1, keepdim=True)
    wet = torch.fft.irfft(torch.fft.rfft(v, n + L) * torch.fft.rfft(ir, n + L), n + L)[:, :n]
    amt = torch.rand(b, 1, device=v.device, generator=g) * .5 * (torch.rand(b, 1, device=v.device, generator=g) < .7)
    return v + amt * dry * wet                       # the vocals of real songs already carry reverb, add none


def slur(v: torch.Tensor, g: torch.Generator, part: float) -> torch.Tensor:
    """Slurred singing: mouth shapes shrink towards their average, syllables run into each other, consonants are weak, the sound is dull. The labels stay those of the clear version, forcing the model to read the remaining cues.

    part: share of samples treated this way. The degree is random per sample; loudness contour and pitch stay the same.
    """
    b, n = v.shape
    d = v.device
    k = torch.rand(b, device=d, generator=g) < part
    if not (m := int(k.sum())):
        return v
    u = lambda lo, hi: torch.rand(m, 1, 1, device=d, generator=g) * (hi - lo) + lo
    win = torch.hann_window(512, device=d)
    V = torch.stft(v[k], 512, 128, window=win, return_complex=True)
    A = V.abs()
    E = (F.avg_pool1d(A.transpose(1, 2), 17, 1, 8, count_include_pad=False).transpose(1, 2) + 1e-5).log()
    e = (A.pow(2).sum(1, keepdim=True) + 1e-8).log() / 2
    w = (e - e.amax(2, keepdim=True) + 1).clamp(-6, 0).exp()                       # silent places do not enter the average
    shape = E - E.mean(1, keepdim=True)
    t = A.shape[2]
    f = torch.fft.rfftfreq(2 * t, device=d)[None, None]

    def blur(x: torch.Tensor, sigma) -> torch.Tensor:                             # Gaussian smoothing over time, with a different width per sample
        return torch.fft.irfft(torch.fft.rfft(x, 2 * t) * torch.exp(-2 * (math.pi * f * sigma) ** 2), 2 * t)[..., :t]

    s = u(1.5, 8.0)                                                                # 12 to 64 ms
    near = blur(shape * w, s) / (blur(w, s) + 1e-3)
    far = (shape * w).sum(2, keepdim=True) / w.sum(2, keepdim=True).clamp_min(1e-3)
    pull = u(0, .7)
    hz = torch.linspace(0, SR / 2, A.shape[1], device=d)[None, :, None]
    dull = -(hz - u(2500, 7000)).clamp_min(0) / 1000 * u(0, .9)
    G = ((1 - pull) * near + pull * far - shape).clamp(-3, 3) + dull
    Y = A * G.exp()
    hiss = (A * (hz > 2800)).pow(2).sum(1, keepdim=True) / (A.pow(2).sum(1, keepdim=True) + 1e-9)
    weak = u(0, 1.5) * (2 * hiss - .3).clamp(0, 1)
    gain = e - (Y.pow(2).sum(1, keepdim=True) + 1e-8).log() / 2 - weak
    v = v.clone()
    v[k] = torch.istft(V * (G + gain).exp(), 512, 128, window=win, length=n)
    return v


def club(v: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Vocal effects common in electronic music and rap: echo, filters, clipping, doubling, robot voice. Each is added to a small share of the samples; timing does not change."""
    b, n = v.shape
    d = v.device
    u = lambda lo=0.0, hi=1.0: torch.rand(b, 1, device=d, generator=g) * (hi - lo) + lo
    loud = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-5
    level = loud(v)
    t = torch.arange(n, device=d)[None]
    at = lambda x, pos: torch.gather(x, 1, pos.clamp(0, n - 1).long().expand(b, n)) * (pos >= 0)
    # robot voice: put the spectral envelope of every vocal frame on a sawtooth chord
    robot = u() < .06
    if robot.any():
        k = robot[:, 0]
        win = torch.hann_window(512, device=d)
        f0 = (80 * 2 ** (u(0, 1.6)))[k]
        tone = sum(((t / SR * f0 * r) % 1) * 2 - 1 for r in (1.0, 1.26, 1.5)) + .05 * torch.randn(int(k.sum()), n, device=d, generator=g)
        V, C = (torch.stft(x, 512, 128, window=win, return_complex=True) for x in (v[k], tone))
        env = lambda X: F.avg_pool1d(X.abs().transpose(1, 2), 13, 1, 6, count_include_pad=False).transpose(1, 2) + 1e-4
        v = v.clone(); v[k] = torch.istft(C / env(C) * env(V), 512, 128, window=win, length=n)
    # add a copy that is slightly out of tune and a little late
    pos = t - SR * (u(.012, .03) + u(.001, .004) * torch.sin(6.283 * u(.3, 1.5) * t / SR))
    v = v + (u() < .1) * u(.4, .9) * at(v, pos)
    # clipping
    drive = u(2, 12) / (4 * loud(v))
    v = torch.where(u() < .1, torch.tanh(v * drive) / drive, v)
    # keep one band only: telephone sound, low-pass
    if (cut := u() < .12).any():
        freq = torch.fft.rfftfreq(n, 1 / SR, device=d)[None]
        lo, hi = u(0, 500), 900 * 2 ** u(0, 2.6)
        v = torch.where(cut, torch.fft.irfft(torch.fft.rfft(v) * torch.sigmoid((freq - lo) / 60) * torch.sigmoid((hi - freq) / 150), n), v)
    # echo
    gap, fade, wet = (SR * u(.14, .55)).round(), u(.3, .6), (u() < .18) * u(.2, .6)
    v = v + wet * sum(fade ** (k - 1) * at(v, t - k * gap) for k in (1, 2, 3))
    return v * level / loud(v)


def harsh(v: torch.Tensor, g: torch.Generator, part: float) -> torch.Tensor:
    """Shouting and screaming: pitch becomes hard to hear, breath noise covers the voice, with roughness at tens of hertz and distortion. Mouth shapes do not change, so the labels stay.

    part: share of samples treated this way. The amount of breath noise and roughness is random per sample.
    """
    b, n = v.shape
    d = v.device
    k = torch.rand(b, device=d, generator=g) < part
    if not (m := int(k.sum())):
        return v
    u = lambda lo=0.0, hi=1.0: torch.rand(m, 1, device=d, generator=g) * (hi - lo) + lo
    x, win = v[k], torch.hann_window(512, device=d)
    loud = lambda y: y.pow(2).mean(1, keepdim=True).sqrt() + 1e-5
    level = loud(x)
    X, N = (torch.stft(y, 512, 128, window=win, return_complex=True) for y in (x, torch.randn(m, n, device=d, generator=g)))
    env = lambda Y: F.avg_pool1d(Y.abs().transpose(1, 2), 11, 1, 5, count_include_pad=False).transpose(1, 2) + 1e-5
    breath = torch.istft(N / env(N) * env(X), 512, 128, window=win, length=n)               # same mouth shapes, voiced with noise instead
    mixw = u(.25, 1)
    y = (1 - mixw) * x + mixw * breath * (loud(x) / loud(breath))
    # roughness: irregular swings 25 to 90 times a second, with a drifting rate
    t = torch.arange(n, device=d)[None] / SR
    wob = F.interpolate(torch.randn(m, 1, 160, device=d, generator=g), n, mode="linear", align_corners=True)[:, 0]
    y = y * (1 - u(0, .8) * (.5 + .5 * torch.sin(6.283 * (u(25, 90) * t + .6 * wob))))
    drive = u(1.5, 8) / (4 * loud(y))
    y = torch.tanh(y * drive) / drive
    v = v.clone(); v[k] = y * level / loud(y)
    return v


def pump(m: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Side-chain compression: the whole song ducks whenever the kick drum hits."""
    b, n = m.shape
    u = lambda lo=0.0, hi=1.0: torch.rand(b, 1, device=m.device, generator=g) * (hi - lo) + lo
    beat = (torch.arange(n, device=m.device)[None] / SR / u(.34, .6) + u()) % 1
    return m * torch.where(u() < .1, 1 - u(.4, .85) * torch.exp(-beat * 5), torch.ones_like(m))


def level(b: int, g: torch.Generator, loud: float = 0.0) -> torch.Tensor:
    """By how many dB the vocals exceed the accompaniment, per sample. loud: share of samples where the accompaniment is 4 to 12 dB louder than the vocals; the rest follow the usual distribution."""
    u = lambda f: f(b, 1, device=g.device, generator=g)
    db = (u(torch.randn) * 6 + 1).clamp(-9, 18)
    return torch.where(u(torch.rand) < loud, -4 - 8 * u(torch.rand), db)


def mix(v: torch.Tensor, i: torch.Tensor, g: torch.Generator, fixed_db: float | None = None, db: torch.Tensor | None = None) -> torch.Tensor:
    b = len(v)
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-5
    if db is None:
        db = torch.full((b, 1), fixed_db, device=v.device) if fixed_db is not None else level(b, g)
    vr = (v.pow(2).sum(1, keepdim=True) / (v.abs() > 1e-4).sum(1, keepdim=True).clamp_min(1)).sqrt() + 1e-5   # measure loudness only where there is sound
    m = v / vr + i / rms(i) * 10 ** (-db / 20)
    if fixed_db is None:
        dry = torch.rand(b, 1, device=v.device, generator=g) < .08
        m = torch.where(dry, v / vr, m)
        lvl = torch.randn(b, 1, device=v.device, generator=g) * 4 - 20
    else:
        lvl = torch.full((b, 1), -20., device=v.device)
    return m / rms(m) * 10 ** (lvl / 20)


def solo(v: torch.Tensor) -> torch.Tensor:
    """Vocals only, at -20 dB where there is sound."""
    return v / ((v.pow(2).sum(1, keepdim=True) / (v.abs() > 1e-4).sum(1, keepdim=True).clamp_min(1)).sqrt() + 1e-5) * .1


def spec_aug(m: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    b, f, t = m.shape
    d = m.device
    curve = F.interpolate(torch.randn(b, 1, 6, device=d, generator=g) * .25, f, mode="linear", align_corners=True)
    m = m + curve.transpose(1, 2)
    fr, tm = torch.arange(f, device=d)[None], torch.arange(t, device=d)[None]
    for _ in range(2):
        w = torch.rand(b, 1, device=d, generator=g) * 12
        s = torch.rand(b, 1, device=d, generator=g) * (f - w)
        m = m.masked_fill(((fr >= s) & (fr < s + w))[:, :, None], 0)
        w = torch.rand(b, 1, device=d, generator=g) * 20                 # mask at most 0.2 seconds
        s = torch.rand(b, 1, device=d, generator=g) * (t - w)
        m = m.masked_fill(((tm >= s) & (tm < s + w))[:, None], 0)
    return m
