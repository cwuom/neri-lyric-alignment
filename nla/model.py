"""The alignment model: mel spectrogram in; a phone distribution every 20 ms and a "a unit starts here" score out. Same structure as the one used for the phone speed tests."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .const import FPS, HOP, MELS, N_FFT, SR  # noqa: F401 other scripts import it from here
from .phones import PHONES


@dataclass(frozen=True)
class Tier:
    name: str
    dim: int
    blocks: int
    heads: int


TIERS = {t.name: t for t in (Tier("T", 128, 8, 4), Tier("S", 192, 10, 4), Tier("B", 288, 12, 6))}


def mel_matrix() -> torch.Tensor:
    """HTK triangular mel filters, 30 to 7800 Hz. [bins, MELS]"""
    m = lambda f: 2595 * torch.log10(1 + f / 700)
    edge = torch.linspace(m(torch.tensor(30.)).item(), m(torch.tensor(7800.)).item(), MELS + 2)
    f = m(torch.linspace(0, SR / 2, N_FFT // 2 + 1))[:, None]
    up = (f - edge[:-2]) / (edge[1:-1] - edge[:-2])
    down = (edge[2:] - f) / (edge[2:] - edge[1:-1])
    return torch.minimum(up, down).clamp_min(0)


class Mel(nn.Module):
    """Waveform [B, N] -> log mel [B, MELS, N / HOP]. Frame k is centred at k * 10 + 5 ms."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("win", torch.hann_window(400), persistent=False)
        self.register_buffer("fb", mel_matrix(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1] // HOP
        p = (N_FFT - HOP) // 2
        x = F.pad(x, (p, p + HOP))
        s = torch.stft(x, N_FFT, HOP, 400, self.win, center=False, return_complex=True)[..., :n]
        e = s.real ** 2 + s.imag ** 2
        return (torch.log((e.transpose(1, 2) @ self.fb).clamp_min(1e-6)).transpose(1, 2) + 4) / 4


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, drop: float) -> None:
        super().__init__()
        self.heads = heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.pre = nn.Linear(dim, 2 * dim)
        self.dw = nn.Conv1d(dim, dim, 15, padding=7, groups=dim)
        self.post = nn.Linear(dim, dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 3 * dim), nn.SiLU(), nn.Linear(3 * dim, dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.pre(self.n1(x)), dim=-1)
        x = x + self.drop(self.post(F.silu(self.dw(h.transpose(1, 2)).transpose(1, 2))))
        b, t, d = x.shape
        q, k, v = (y.view(b, t, self.heads, d // self.heads).transpose(1, 2) for y in self.qkv(self.n2(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.ff(self.n3(x)))


class Aligner(nn.Module):
    def __init__(self, tier: Tier, drop: float = 0.0, ctc: int = 0) -> None:
        """ctc: adds a second output that learns from ZIPA; the value is its number of symbols, 0 means none."""
        super().__init__()
        d = tier.dim
        self.tier = tier
        self.stem = nn.Sequential(nn.Conv1d(MELS, d, 5, stride=2, padding=2), nn.SiLU(),
                                  nn.Conv1d(d, d, 5, stride=2, padding=2, groups=d), nn.Conv1d(d, d, 1), nn.SiLU())
        self.blocks = nn.ModuleList(Block(d, tier.heads, drop) for _ in range(tier.blocks))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2 * (len(PHONES) + 1))
        self.ctc = nn.Linear(d, 2 * ctc) if ctc else None

    def forward(self, mel: torch.Tensor):
        """[B, MELS, T] -> [B, T / 2, phones + 1]; the last column is the unit-onset score (before the sigmoid). With ctc, also returns [B, T / 2, ctc]"""
        x = self.stem(mel).transpose(1, 2)
        for b in self.blocks:
            x = b(x)
        b, t, _ = x.shape
        x = self.norm(x)
        y = self.head(x).view(b, 2 * t, len(PHONES) + 1)
        return y if self.ctc is None else (y, self.ctc(x).view(b, 2 * t, -1))
