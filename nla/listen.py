"""Run a trained model over a whole song, and align lyrics to the result with the Python aligners (the aligner of the app is in nla/app.py)."""
from __future__ import annotations

import pathlib

import numpy as np
import torch

from .align import ctc_align, fill, hmm_align
from .model import FPS, SR, TIERS, Aligner, Mel
from .zipa import SIZE

WIN, CTX = 20 * SR, 2 * SR        # 20 seconds at a time, 2 seconds on each side are context only


def load_audio(path: str | pathlib.Path, level: bool = True) -> np.ndarray:
    import soundfile as sf
    import soxr
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = soxr.resample(x.mean(1), sr, SR).astype(np.float32)
    return x * (.1 / (np.sqrt(np.mean(x ** 2)) + 1e-6)) if level else x       # same loudness as in training


def windows(x: np.ndarray) -> torch.Tensor:
    """The song as log mel windows [n, 80, 2000], 16 new seconds each."""
    core = WIN - 2 * CTX
    n = (len(x) + core - 1) // core
    y = np.pad(x, (CTX, n * core - len(x) + CTX))
    return Mel()(torch.from_numpy(np.stack([y[i * core:i * core + WIN] for i in range(n)]))).contiguous()


@torch.inference_mode()
def posterior(model, mel, x: np.ndarray, dev: str, head: str) -> np.ndarray:
    core = WIN - 2 * CTX
    n = (len(x) + core - 1) // core
    y = np.pad(x, (CTX, n * core - len(x) + CTX))
    b = torch.from_numpy(np.stack([y[i * core:i * core + WIN] for i in range(n)])).to(dev)
    def net(c):
        y = model(mel(c))
        return (y if not isinstance(y, tuple) else y[head == "ctc"]).float()
    out = torch.cat([net(c) for c in b.split(16)])
    k = CTX * FPS // SR
    out = out[:, k:-k].flatten(0, 1)[:len(x) * FPS // SR]
    if head == "ctc":
        return out.log_softmax(-1).cpu().numpy()
    return torch.cat([out[:, :-1].log_softmax(-1), torch.nn.functional.logsigmoid(out[:, -1:])], 1).cpu().numpy()


def align(lp: np.ndarray, ons: np.ndarray | None, units: list, starts: list | None, end: float, star: float, onw: float) -> list[list[float]]:
    """When ons is None, use the output that learned from ZIPA with the CTC aligner; otherwise the phone output with the HMM aligner."""
    go = (lambda p, o, u: ctc_align(p, u, star_cost=star)) if ons is None else (lambda p, o, u: hmm_align(p, u, o, star_cost=star, onset_w=onw))
    if starts is None:
        return [[round(t / FPS, 3) for t in l] for l in fill(go(lp, ons, units))]
    out = []
    for i, t in enumerate(starts):
        e = min(starts[i + 1] if i + 1 < len(starts) else end, t + 30) + .3
        f0, f1 = int(max(0, t - .3) * FPS), min(len(lp), int(e * FPS))
        f1 = min(len(lp), max(f1, f0 + 2 * sum(map(len, units[i])) + 3))
        out.append([round((f0 + q) / FPS, 3) for q in fill(go(lp[f0:f1], None if ons is None else ons[f0:f1], [units[i]]))[0]])
    return out


def load_model(path: str | pathlib.Path, dev: str = "cuda") -> tuple[Aligner, dict]:
    """The averaged weights of a checkpoint, and the checkpoint itself."""
    c = torch.load(path, map_location=dev, weights_only=True)
    model = Aligner(TIERS[c["tier"]], ctc=SIZE if "ctc.weight" in c["ema"] else 0).to(dev); model.load_state_dict(c["ema"])
    return model.eval(), c


def hear(path: str | pathlib.Path, x: np.ndarray, dev: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """What a model hears in a song: log probabilities of the symbols [frames, 127] and log odds of someone singing [frames]. Takes a checkpoint (.pt) or an exported file (.pte, needs executorch)."""
    if str(path).endswith(".pte"):
        from executorch.runtime import Runtime
        run, k = Runtime.get().load_program(str(path)).load_method("forward"), CTX * FPS // SR
        y = np.concatenate([np.array(run.execute([w[None].contiguous()])[0])[0, k:-k] for w in windows(x)])[:len(x) * FPS // SR]
        lp = y[:, :SIZE]
        return (lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)).astype(np.float32), y[:, SIZE].astype(np.float32)
    model, mel = load_model(path, dev)[0], Mel().to(dev)
    q = posterior(model, mel, x, dev, "hmm")                  # column 0 is nobody singing, the last column is the unit onset
    return posterior(model, mel, x, dev, "ctc").astype(np.float32), (np.logaddexp.reduce(q[:, 1:-1], axis=1) - q[:, 0]).astype(np.float32)
