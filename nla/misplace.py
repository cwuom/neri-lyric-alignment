"""Puts a line of lyrics where it does not belong and measures the confidence the model gives it. Used only in training and checks.

Confidence is computed as in the app: find the best placement, take the highest probability of every symbol within its frames, then average over the line (lineConfidence in neri_lyricalign_ctc.cpp).
Lyrics and times both come from what the old model hears in the isolated vocals, so real songs without word labels can be used too.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

FOREIGN = 1.0                # how far, per frame, vocals outside the lyrics lie below the most likely symbol; same as the app
NEAR = 4                     # for the correct placement, this many frames around the true time count as correct
LOWEST = -11.0               # no further distinction below this
FIRST = 3                    # smaller ids are the blank and special symbols
UNLIKE = -3.0                # where the target finds it even more plausible than this, the content is usually really similar, so it does not count as misplaced
FLOOR = -4.0                 # pushing the confidence of misplaced lines down to 0.018 is enough; the lowest threshold in the app is 0.015 to 0.03


def phrases(target: torch.Tensor, g: torch.Generator, most: int = 20, least: int = 8) -> tuple[torch.Tensor, ...]:
    """Pick one line from every sample: `least` to `most` symbols sung in a row. target is [B, T, symbols] log probabilities.

    Returns (symbols [B, most], times [B, most], count [B]); samples where nothing can be picked get count 0.
    """
    b, t, _ = target.shape
    p, a = target.max(-1)
    a = torch.where(p > -.7, a, 0)                                   # drop anything without a better than even chance
    new = (a >= FIRST) & (a != F.pad(a, (1, 0))[:, :-1])
    nth = new.cumsum(1)                                              # how many have been sung up to this frame
    total = nth[:, -1]
    size = torch.randint(least, most + 1, (b,), device=target.device, generator=g)
    first = (torch.rand(b, device=target.device, generator=g) * (total - size + 1).clamp_min(1)).long()
    frame = torch.full((b, int(total.max()) + most + 2), t, device=target.device)
    w, f = new.nonzero(as_tuple=True)
    frame[w, nth[w, f] - 1] = f
    at = frame.gather(1, first[:, None] + torch.arange(most, device=target.device))
    inside = torch.arange(most, device=target.device) < size[:, None]
    gap = (at[:, 1:] - at[:, :-1]).masked_fill(~inside[:, 1:], 0).amax(1)
    size = torch.where((total >= size) & (gap < 75), size, 0)        # a pause of more than 1.5 seconds inside means it is not one line
    sym = a.gather(1, at.clamp_max(t - 1))
    return torch.where(inside, sym, 0), torch.where(inside, at, 0), size


def right_place(lp: torch.Tensor, sym: torch.Tensor, at: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Mean log confidence of the line at its true position [B]."""
    b, t, _ = lp.shape
    near = (at[..., None] + torch.arange(-NEAR, NEAR + 1, device=lp.device)).clamp(0, t - 1)
    row = torch.arange(b, device=lp.device)[:, None, None]
    best = lp[row, near, sym[..., None]].amax(-1).clamp_min(LOWEST)
    return (best * (torch.arange(sym.shape[1], device=lp.device) < size[:, None])).sum(1) / size.clamp_min(1)


def best_path(lp: torch.Tensor, blank: torch.Tensor, top: torch.Tensor, sym: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Which symbol every frame falls on [N, T], -1 when on none. lp holds the log probabilities of the symbols [N, T, L].

    States are: before, symbol, blank, symbol ... after; both ends may hold vocals that are not in the lyrics.
    The frame loop runs on the CPU: the data is tiny and on a GPU every frame would wait for a round trip, tens of times slower. Compiled when numba is available; same result as plain_path.
    """
    x = [v.detach().float().cpu().numpy() for v in (lp, blank, top)] + [v.cpu().numpy().astype(np.int64) for v in (sym, size)]
    return torch.from_numpy((fast_path or plain_path)(*x)).to(lp.device)


def loop_path(lp, blank, top, sym, size):
    n, t, m = lp.shape
    out = np.full((n, t), -1, np.int64)
    for i in prange(n):
        last = 2 * max(int(size[i]), 1)
        v = np.full(last + 1, np.float32(-1e9), np.float32)
        back = np.zeros((t, last + 1), np.uint8)
        other = max(blank[i, 0], top[i, 0] - np.float32(FOREIGN))
        v[0], v[1] = other, lp[i, 0, 0]
        for f in range(1, t):
            other = max(blank[i, f], top[i, f] - np.float32(FOREIGN))
            for s in range(last, -1, -1):                            # from back to front, so earlier states still hold the previous frame
                best, b = v[s], 0
                if s >= 1 and v[s - 1] > best:
                    best, b = v[s - 1], 1
                if s >= 3 and s % 2 == 1 and sym[i, s // 2] != sym[i, s // 2 - 1] and v[s - 2] > best:    # the blank between two different symbols may be left out
                    best, b = v[s - 2], 2
                back[f, s] = b
                v[s] = best + (lp[i, f, s // 2] if s % 2 == 1 else other if s == 0 or s == last else blank[i, f])
        s = last if v[last] >= v[last - 1] else last - 1
        for f in range(t - 1, -1, -1):
            if s % 2 == 1:
                out[i, f] = s // 2
            s -= int(back[f, s])
    return out


try:
    from numba import njit, prange, set_num_threads
    set_num_threads(4)                                               # the data-loading processes need the CPU as well
    fast_path = njit(parallel=True, cache=True)(loop_path)
except ImportError:
    prange, fast_path = range, None


def plain_path(lp: np.ndarray, blank: np.ndarray, top: np.ndarray, sym: np.ndarray, size: np.ndarray) -> np.ndarray:
    n, t, m = lp.shape
    last = 2 * np.maximum(size, 1)[:, None]                          # the state after the line is finished. Lines that could not be picked go through as well, the caller ignores their result
    states, row = 2 * m + 1, np.arange(n)
    other = np.maximum(blank, top - FOREIGN)
    emit = np.repeat(blank[..., None], states, 2)
    emit[..., 1::2] = lp
    emit[..., 0] = other
    emit[row, :, last[:, 0]] = other
    emit = np.where(np.arange(states) > last[:, None], np.float32(-1e9), emit).transpose(1, 0, 2)
    skip = np.full((n, states - 2), -1e9, np.float32)                # the blank between two different symbols may be left out
    skip[:, 1::2] = np.where(sym[:, 1:] != sym[:, :-1], 0, np.float32(-1e9))
    v = np.full((n, states), -1e9, np.float32)
    v[:, :2] = emit[0, :, :2]
    back = np.zeros((t, n, states), np.uint8)
    for f in range(1, t):
        best, b = v.copy(), back[f]
        step = v[:, :-1] > best[:, 1:]
        best[:, 1:][step] = v[:, :-1][step]; b[:, 1:][step] = 1
        jump = v[:, :-2] + skip
        far = jump > best[:, 2:]
        best[:, 2:][far] = jump[far]; b[:, 2:][far] = 2
        v = best + emit[f]
    s = np.where(v[row, last[:, 0]] >= v[row, last[:, 0] - 1], last[:, 0], last[:, 0] - 1)
    path = np.zeros((n, t), np.int64)
    for f in range(t - 1, -1, -1):
        path[:, f] = s
        s = s - back[f, row, s]
    return np.where(path % 2 == 1, path // 2, -1)


def places(at: torch.Tensor, size: torch.Tensor, frames: int, g: torch.Generator, longest: int = 300) -> tuple[torch.Tensor, ...]:
    """Find a wrong place for every line: half inside the same sample away from itself, half in another sample. Returns (sample, start, length)."""
    b, d = len(at), at.device
    u = lambda: torch.rand(b, device=d, generator=g)
    first = at[:, 0]
    end = at.gather(1, (size - 1).clamp_min(0)[:, None])[:, 0]
    length = ((end - first + 10) * (.7 + 1.1 * u())).long().clamp(40, longest)
    before, after = (first - 5 - length).clamp_min(0), (frames - end - 5 - length).clamp_min(0)    # how many start positions are available before and after it
    k = (u() * (before + after)).long()
    start = torch.where(k < before, k, end + 5 + k - before)
    same = (u() < .5) & (before + after > 0)
    who = (torch.arange(b, device=d) + torch.randint(1, b, (b,), device=d, generator=g)) % b
    return torch.where(same, torch.arange(b, device=d), who), torch.where(same, start, (u() * (frames - length)).long()), length


def anywhere(at: torch.Tensor, size: torch.Tensor, frames: int, g: torch.Generator) -> tuple[torch.Tensor, ...]:
    """Anywhere in the window except the true position: this finds the most convincing wrong place, which is how misplaced lines arise in the app.

    Returns (sample, start, length, first start to avoid, last start to avoid). Half in its own sample, half in another one.
    """
    b, d = len(at), at.device
    me = torch.arange(b, device=d)
    same = torch.rand(b, device=d, generator=g) < .5
    end = at.gather(1, (size - 1).clamp_min(0)[:, None])[:, 0]
    who = torch.where(same, me, (me + torch.randint(1, b, (b,), device=d, generator=g)) % b)
    return who, torch.zeros_like(who), torch.full_like(who, frames), torch.where(same, at[:, 0] - NEAR - 2, 0), torch.where(same, end + NEAR + 2, 0)


def beside(at: torch.Tensor, size: torch.Tensor, frames: int, g: torch.Generator) -> tuple[torch.Tensor, ...]:
    """The 1 to 2 seconds right before or after a short word. The first word of a line is often pulled towards the sound there. Returns (sample, start, length, symbols left); the count becomes 0 where it does not fit."""
    b, d = len(at), at.device
    u = lambda: torch.rand(b, device=d, generator=g)
    first = at[:, 0]
    end = at.gather(1, (size - 1).clamp_min(0)[:, None])[:, 0]
    length = (50 + 50 * u()).long()
    start = torch.where(u() < .7, first - NEAR - 2 - length, end + NEAR + 2)
    late = start.clamp_min(0)
    length = torch.minimum(start + length, torch.full_like(start, frames)) - late
    return torch.arange(b, device=d), late.clamp_max(frames - 1), length.clamp_min(1), torch.where(length >= 25, size, 0)


def wrong_place(lp: torch.Tensor, target: torch.Tensor, sym: torch.Tensor, size: torch.Tensor, who: torch.Tensor, start: torch.Tensor, length: torch.Tensor,
                avoid_from: torch.Tensor | None = None, avoid_to: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Log confidence given by the student and by the target when the line is put elsewhere, [B] each. If the target also finds it plausible, the content there really is similar."""
    b, t, _ = lp.shape
    d = lp.device
    longest = int(length.max())
    f = start[:, None] + torch.arange(longest, device=d)
    inside = torch.arange(longest, device=d) < length[:, None]
    f = torch.where(inside, f, start[:, None]).clamp(0, t - 1)
    row = who[:, None]
    usable = inside if avoid_from is None else inside & ((f < avoid_from[:, None]) | (f >= avoid_to[:, None]))
    pick = lambda x: x[row[..., None], f[..., None], sym[:, None]].masked_fill(~usable[..., None], -1e4)
    mine = pick(lp)
    blank = lp[row, f, 0].detach().masked_fill(~inside, 0)           # once finished, stay in the last state without further cost
    top = lp[row, f].detach().amax(-1).masked_fill(~inside, FOREIGN)
    on = best_path(mine.detach(), blank, top, sym, size)[..., None] == torch.arange(sym.shape[1], device=d)
    have = torch.arange(sym.shape[1], device=d) < size[:, None]
    mean = lambda e: (e.clamp_min(LOWEST) * have).sum(1) / size.clamp_min(1)
    wide = F.max_pool1d(on.float().transpose(1, 2), 2 * NEAR + 1, 1, NEAR).transpose(1, 2) > 0
    return mean(mine.masked_fill(~on, -1e4).amax(1)), mean(pick(target).masked_fill(~wide, -1e4).amax(1))


def misplace_loss(z: torch.Tensor, target: torch.Tensor, g: torch.Generator, tries: int = 2, words: bool = False, hard: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Confidence in the wrong place must not exceed the target's, confidence in the right place must not fall below it. Returns (loss for wrong places, loss for right places).

    z is the student's output, target the log probabilities to aim for, both [B, T, symbols]. `tries` lines are picked per sample and computed together, so the loop runs once.

    hard: search the whole window for the most convincing wrong place instead of picking one at random.
    words: additionally pick a short word of 2 to 4 symbols and put it right before or after its own position.
    """
    lp = z.float().log_softmax(-1)
    b, t, _ = lp.shape
    picked = [phrases(target, g) for _ in range(tries)]
    nowhere = torch.zeros(b, dtype=torch.long, device=lp.device)
    spots = [anywhere(a, s, t, g) if hard else (*places(a, s, t, g, 240), nowhere, nowhere) for _, a, s in picked]
    if words:
        s, a, n = phrases(target, g, 4, 2)
        *spot, n = beside(a, n, t, g)
        wide = lambda x: F.pad(x, (0, picked[0][0].shape[1] - 4))
        picked.append((wide(s), wide(a), n)); spots.append((*spot, nowhere, nowhere))
    sym, at, size = (torch.cat(x) for x in zip(*picked))
    wrong, similar = wrong_place(lp, target, sym, size, *(torch.cat(x) for x in zip(*spots)))
    row = torch.arange(b, device=lp.device).repeat(len(picked))
    right, known = (right_place(x[row], sym, at, size) for x in (lp, target))
    bound = lambda gap: F.softplus(2 * gap) / 2
    have = size > 0
    fair = have & (similar < UNLIKE)
    mean = lambda x, k: (x * k).sum() / k.sum().clamp_min(1)
    return mean(bound(wrong - similar.clamp_min(FLOOR)), fair), mean(bound(known - right), have)
