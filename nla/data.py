"""The training-process side: starts several synthesis processes without PyTorch and reads batches from shared memory."""
from __future__ import annotations

import atexit
import pathlib
import queue
import subprocess
import sys
import threading
from multiprocessing import shared_memory

import numpy as np
import torch

from .const import TOP
from .synth import SAMPLE_BYTES, VOC_SCALE, Sampler, build_index, fill, slot_views


def to_tensors(views, dev: str):
    v, i, l, o, t = (torch.from_numpy(np.asarray(x)).to(dev) for x in views)
    return v.float() / VOC_SCALE, i.float() / 32768, l.long(), o.float() / 255, t[..., :TOP].long(), t[..., TOP:].float() / 255


class Loader:
    """next() returns (vocals, accompaniment, phones, unit onsets, teacher symbols, teacher probabilities) on the GPU. Each synthesis process writes its own few slots in turn."""

    def __init__(self, root: str, split: str, seed: int, batch: int, workers: int, dev: str = "cuda", slots: int = 2, real: float = 0.0, hard: float = 0.0, hum: float = 0.0) -> None:
        build_index(pathlib.Path(root))
        self.batch, self.dev, self.ready = batch, dev, queue.Queue()
        self.shm = shared_memory.SharedMemory(create=True, size=workers * slots * batch * SAMPLE_BYTES)
        self.procs = []
        home = pathlib.Path(__file__).resolve().parents[1]
        for w in range(workers):
            p = subprocess.Popen([sys.executable, "-m", "nla.synth", str(pathlib.Path(root).resolve()), split, str(seed), str(w), str(batch), self.shm.name, str(real), str(hard), str(hum)],
                                 cwd=home, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            self.procs.append(p)
            for s in range(slots):
                p.stdin.write(f"{w * slots + s}\n")
            p.stdin.flush()
            threading.Thread(target=self._listen, args=(p,), daemon=True).start()
        atexit.register(self.close)

    def _listen(self, p) -> None:
        for line in p.stdout:
            self.ready.put((p, int(line)))
        self.ready.put((p, -1))

    def __next__(self):
        p, s = self.ready.get()
        if s < 0:
            raise RuntimeError("a data-synthesis process exited unexpectedly")
        out = to_tensors(slot_views(self.shm.buf, self.batch, s), self.dev)
        if self.dev == "cuda":
            torch.cuda.synchronize()                      # only let the synthesis process overwrite this slot once the copy is finished
        p.stdin.write(f"{s}\n"); p.stdin.flush()
        return out

    def close(self) -> None:
        for p in self.procs:
            p.kill()
        self.procs = []
        try:
            self.shm.close(); self.shm.unlink()
        except (FileNotFoundError, BufferError):
            pass


def fixed_batches(root: str, split: str, seed: int, count: int, batch: int, dev: str = "cpu", real: float = 0.0, hum: float = 0.0) -> list:
    """A fixed set of batches, used for validation and for estimating the prior."""
    build_index(pathlib.Path(root))
    s, out = Sampler(root, split, seed, real, hum=hum), []
    for _ in range(count // batch):
        views = slot_views(bytearray(batch * SAMPLE_BYTES), batch, 0)
        fill(s, views)
        out.append(to_tensors(views, dev))
    return out
