"""The teacher: ZIPA-CR small, a universal phone recogniser. Inference only; the weights are downloaded separately (docs/data.md)."""
from __future__ import annotations

import numpy as np

from .paths import ZIPA

CORE, CTX = 24.0, 3.0      # 24 seconds per chunk with 3 seconds of context on both sides


def session(threads: int = 6):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.log_severity_level = 3; o.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(ZIPA / "model.fp16.onnx"), sess_options=o, providers=["CPUExecutionProvider"])


def fbank(x: np.ndarray) -> np.ndarray:
    import kaldi_native_fbank as knf
    o = knf.FbankOptions()
    o.frame_opts.dither = 0
    o.frame_opts.snip_edges = False
    o.frame_opts.samp_freq = 16000
    o.mel_opts.num_bins = 80
    o.mel_opts.high_freq = -400
    f = knf.OnlineFbank(o)
    f.accept_waveform(16000, x.tolist())
    f.input_finished()
    return np.stack([f.get_frame(i) for i in range(f.num_frames_ready)])


def posterior(sess, x: np.ndarray) -> tuple[np.ndarray, float]:
    """Log probabilities per frame for the whole song, and the seconds per frame."""
    feat = fbank(x)
    core, ctx = int(CORE * 100), int(CTX * 100)
    half = sess.get_inputs()[0].type == "tensor(float16)"
    out, hop = [], None
    for s in range(0, len(feat), core):
        a, b = max(0, s - ctx), min(len(feat), s + core + ctx)
        f = feat[a:b]
        if len(f) < 100:
            f = np.pad(f, ((0, 100 - len(f)), (0, 0)), constant_values=-15.9)
        y = sess.run(None, {"x": f[None].astype(np.float16 if half else np.float32), "x_lens": np.array([len(f)], np.int64)})[0][0]
        hop = hop or round(len(f) / len(y))
        n = (min(len(feat), s + core) - s) // hop
        k = (s - a) // hop
        out.append(y[k:k + n].astype(np.float32))
    return np.concatenate(out), hop / 100
