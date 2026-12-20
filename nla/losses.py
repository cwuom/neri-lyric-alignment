"""What the model is trained to match: phone labels, the teacher, older models, and the vocals without accompaniment."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .const import MELS, UNSURE, VOICED
from .model import Aligner

QUIET = -.5


def zipa_logp(tid: torch.Tensor, tp: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand the stored top four into full log probabilities, sharing the remainder equally among the other symbols. Frames without ZIPA output give False in the second return value."""
    known = tp.sum(-1) > 0
    p = tp.clamp_min(.5 / 255)
    tail = (1 - p.sum(-1, keepdim=True)).clamp_min(.5 / 255) / (size - tp.shape[-1])
    return tail.expand(*tp.shape[:-1], size).scatter_reduce(-1, tid, p, "amax").log(), known       # in pure blank frames all four ids are 0, take the largest


def sung_logit(y: torch.Tensor) -> torch.Tensor:
    """Log odds of someone singing versus nobody. The last column is the unit-onset score and is left out."""
    y = y.float()
    return y[..., 1:-1].logsumexp(-1) - y[..., 0]


def losses(y: torch.Tensor, lab: torch.Tensor, ons: torch.Tensor, both_sides: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """both_sides: when a sample has no frame marked "nobody sings", its "someone sings" marks are ignored too. Seeing only one side would teach that someone is always singing."""
    k = lab < VOICED
    z = y[..., :-1].float()
    ce = F.cross_entropy(z.flatten(0, 1), torch.where(k, lab, UNSURE).flatten(), label_smoothing=.03, ignore_index=UNSURE, reduction="sum") / k.sum().clamp_min(1)
    u = lab == VOICED
    if both_sides:
        u = u & (lab == 0).any(1, keepdim=True)
    if u.any():                                     # only known that someone is singing: any phone is fine except "silence"
        sung = z[..., 1:].logsumexp(-1) - z.logsumexp(-1)
        ce = (ce * k.sum() - (sung * u).sum()) / (k.sum() + u.sum()).clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(y[..., -1].float(), ons, pos_weight=torch.tensor(4., device=y.device), reduction="none")
    return ce, (bce * k).sum() / k.sum().clamp_min(1)


def distill(z: torch.Tensor, tid: torch.Tensor, tp: torch.Tensor, rest: bool = False, only: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy against the teacher's probabilities per frame. Frames with a phone are rare and get 4 times the weight. Frames without teacher output are all 0 and do not count.

    rest: learn everything outside the teacher's top four as one extra class instead of scaling the top four up to 1. only: count only these frames, still averaged over the whole batch.
    """
    s = tp.sum(-1)
    if rest:
        l = z.float().log_softmax(-1)
        s = torch.where(s > 0, s.clamp_min(1.0), s)                    # rounding can push the sum slightly above 1
        p = tp / s.clamp_min(1.0)[..., None]
        q = (1 - p.sum(-1)).clamp_min(0)
        other = torch.log((1 - l.gather(-1, tid).exp().sum(-1)).clamp_min(1e-6))
        w = (s > 0) * (1 + 3 * (1 - (p * (tid == 0)).sum(-1)))
        return (-((p * l.gather(-1, tid)).sum(-1) + q * other) * _pick(w, only)).sum() / w.sum().clamp_min(1)
    p = tp / s.clamp_min(1e-3)[..., None]
    w = (s > 0) * (1 + 3 * (1 - (p * (tid == 0)).sum(-1)))
    return (-(p * z.float().log_softmax(-1).gather(-1, tid)).sum(-1) * _pick(w, only)).sum() / w.sum().clamp_min(1)


def _pick(w: torch.Tensor, only: torch.Tensor | None) -> torch.Tensor:
    return w if only is None else w * only


def keep_close(z: torch.Tensor, t: torch.Tensor, only: torch.Tensor | None = None) -> torch.Tensor:
    """Stay consistent with the combined opinion of several old models: average their log probabilities, renormalise, learn the full distribution. Frames with a phone get 4 times the weight."""
    p = t.softmax(-1)
    w = 1 + 3 * (1 - p[..., 0])
    return ((p * (t.log_softmax(-1) - z.float().log_softmax(-1))).sum(-1) * _pick(w, only)).sum() / w.sum()


class VocalSpectrum(torch.nn.Module):
    """Training only: predict the mel spectrogram of the isolated vocals from a middle layer, pushing the early layers to remove the accompaniment. Not saved with the model, no extra work on the phone."""

    def __init__(self, model: Aligner) -> None:
        super().__init__()
        d = model.tier.dim
        self.net = torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Linear(d, 4 * MELS))        # one cell is 4 mel frames
        self.seen = None
        model.blocks[model.tier.blocks // 2 - 1].register_forward_hook(lambda _m, _i, o: setattr(self, "seen", o))

    def forward(self, target: torch.Tensor) -> torch.Tensor:
        b, t, _ = self.seen.shape
        y = self.net(self.seen).view(b, 4 * t, MELS).transpose(1, 2).float()
        return F.smooth_l1_loss(y, target.clamp_min(QUIET), beta=.1)               # very quiet sound is mostly separation residue, do not learn it
