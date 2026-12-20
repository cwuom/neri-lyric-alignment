"""GPU version of teacher_post.py: needs onnxruntime-gpu, which can live in a Python environment of its own (NLA_ORT_PYTHON, see scripts/data/prepare.py). Same output format, and it also stores the total probability outside the top four per frame.

  python scripts/data/teacher_gpu.py song fast
With --full it stores the log probabilities of all symbols per frame (<source>_full.f16) instead of the top four, for nla/guide.py.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nla.const import PACK, TOP
from nla.paths import ZIPA

AUDIO = {"song": "song_voc.i16", "rwc": "rwc_voc.i16"}
CORE, CTX = 2400, 300                           # as in nla/teacher.py: 24-second chunks with 3 seconds of context on both sides
SIZE, BATCH, HOP = CORE + 2 * CTX, 16, 2
STEP = 100                                      # pad lengths to whole seconds. The GPU prepares again for every new length; without this, short clips take more than ten times as long
SILENCE = -15.9                                 # the padding counts as silence, the true length is given to the model separately


def fbank(job: tuple[str, int, int]) -> np.ndarray:
    import kaldi_native_fbank as knf
    path, off, n = job
    o = knf.FbankOptions()
    o.frame_opts.dither = 0; o.frame_opts.snip_edges = False; o.frame_opts.samp_freq = 16000
    o.mel_opts.num_bins = 80; o.mel_opts.high_freq = -400
    f = knf.OnlineFbank(o)
    f.accept_waveform(16000, (np.fromfile(path, np.int16, n, offset=off * 2).astype(np.float32) / 32768).tolist())
    f.input_finished()
    return np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]).astype(np.float32)


def main() -> None:
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):                       # finds the CUDA libraries that come with PyTorch, when it is installed here
        ort.preload_dlls()
    o = ort.SessionOptions(); o.log_severity_level = 3
    sess = ort.InferenceSession(str(ZIPA / "model.fp16.onnx"), sess_options=o, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})])
    assert sess.get_providers()[0] == "CUDAExecutionProvider"

    def infer(chunks: list[np.ndarray]) -> list[np.ndarray]:
        """Run several chunks of the same length class together."""
        size = max(-(-max(map(len, chunks)) // STEP) * STEP, STEP)
        x = np.full((len(chunks) + 1, size, chunks[0].shape[1]), SILENCE, np.float32)
        for row, c in zip(x, chunks):
            row[:len(c)] = c
        # the model expects one full-length item per batch, the silent last row is there for that
        y, n = sess.run(None, {"x": x, "x_lens": np.array([max(len(c), STEP) for c in chunks] + [size], np.int64)})[:2]
        return [a[:m].astype(np.float32) for a, m in zip(y, n[:-1])]

    full = "--full" in sys.argv
    for src in [x for x in sys.argv[1:] if x != "--full"]:
        wav = PACK / (f"{src}_voc.i16" if src.startswith("lyr_") else AUDIO.get(src, f"{src}.i16"))
        es = json.loads((PACK / f"{src}.json").read_text(encoding="utf-8"))
        lens, t0, done = [], time.perf_counter(), 0.0
        with open(PACK / f"{src}_t.part", "wb") as f, open(PACK / f"{src}_rest.part", "wb") as fr, ProcessPoolExecutor(10) as pool:
            many = 128 if src == "song" or src.startswith("lyr_") else 2048
            for k in range(0, len(es), many):
                part = es[k:k + many]
                feats = list(pool.map(fbank, [(str(wav), e["off"], e["n"]) for e in part], chunksize=2))
                todo = []                                       # (segment, start, features, frames to drop on the left, frames to keep)
                for i, x in enumerate(feats):
                    for s in range(0, len(x), CORE):
                        a, b = max(0, s - CTX), min(len(x), s + CORE + CTX)
                        todo.append((i, s, x[a:b], (s - a) // HOP, (min(len(x), s + CORE) - s) // HOP))
                got: dict[tuple[int, int], np.ndarray] = {}
                todo.sort(key=lambda t: len(t[2]))
                at = 0
                while at < len(todo):
                    n = -(-len(todo[at][2]) // STEP); e = at
                    while e < len(todo) and -(-len(todo[e][2]) // STEP) == n and (e - at) * n * STEP < BATCH * SIZE and e - at < 64:
                        e += 1
                    for (i, s, _, l, m), y in zip(todo[at:e], infer([t[2] for t in todo[at:e]])):
                        got[i, s] = y[l:l + m]
                    at = e
                for i, x in enumerate(feats):
                    y = np.concatenate([got[i, s] for s in range(0, len(x), CORE)])
                    if full:
                        f.write(y.astype(np.float16).tobytes()); lens.append(len(y))
                        continue
                    top = np.argpartition(-y, TOP, 1)[:, :TOP]
                    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(y, top, 1), 1), 1)
                    p = np.exp(np.take_along_axis(y, top, 1))
                    f.write(np.concatenate([top.astype(np.uint8), np.round(p * 255).clip(0, 255).astype(np.uint8)], 1).tobytes())
                    fr.write(np.round((1 - p.sum(1)).clip(0, 1) * 255).astype(np.uint8).tobytes())
                    lens.append(len(y))
                done += sum(e["n"] for e in part) / 57.6e6
                if k // many % 10 == 9 or many > 128 or k + many >= len(es):
                    print(f"{src} {min(k + many, len(es))}/{len(es)} parts, {done:.1f} hours, used {(time.perf_counter() - t0) / 60:.1f} minutes", flush=True)
        if full:
            (PACK / f"{src}_t.part").replace(PACK / f"{src}_full.f16"); (PACK / f"{src}_rest.part").unlink()
            np.savez(PACK / f"{src}_full.npz", frames=np.array(lens), pos=np.cumsum([0] + lens[:-1]), size=wav.stat().st_size)
            continue
        (PACK / f"{src}_t.part").replace(PACK / f"{src}_t.u8"); (PACK / f"{src}_rest.part").replace(PACK / f"{src}_rest.u8")
        np.savez(PACK / f"{src}_t.npz", off=np.array([e["off"] for e in es]), frames=np.array(lens), pos=np.cumsum([0] + lens[:-1]), size=wav.stat().st_size)
        t = np.fromfile(PACK / f"{src}_t.u8", np.uint8).reshape(-1, 2 * TOP)
        print(f"{src} done: share of frames that are most likely blank {(t[:, 0] == 0).mean():.1%}, median confidence of the other frames {np.median(t[t[:, 0] > 2, TOP]) / 255:.2f}", flush=True)


if __name__ == "__main__":
    main()
