"""Export a trained model as an ExecuTorch file for the phone: keeps the output that learned from the teacher, 8-bit dynamic quantisation of the linear layers, runs on XNNPACK.

  python scripts/export/export.py runs/t8/last.pt --out export/nla-t.pte [--check song.npz]
Input [1, 80, 2000], log mel of 20 seconds. Output [1, 1000, 128], one row per 20 ms: the first 127 columns are scores of the pronunciation symbols before
log_softmax; the last column is the log odds of someone singing, taken from the output that learned phone times (E47). --plain keeps only the 127 columns.
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch
from torch import nn

from nla.listen import windows
from nla.model import FPS, TIERS, Aligner, Block
from nla.phones import PHONES
from nla.zipa import SIZE


# The two classes below are equivalent to those in nla/model.py, written so that XNNPACK takes the graph as one piece (E38).
# Decomposing matmul adds expand nodes that change no shape, and chunk becomes split; XNNPACK takes neither, which cut the graph into 83 pieces, slow and hungry for memory.
class WholeNorm(nn.Module):
    def __init__(self, ln: nn.LayerNorm) -> None:
        super().__init__()
        self.weight, self.bias, self.eps = ln.weight, ln.bias, ln.eps
        self.register_buffer("avg", torch.full((1, ln.normalized_shape[0], 1), 1.0 / ln.normalized_shape[0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x - torch.bmm(x, self.avg)
        return c / torch.sqrt(torch.bmm(c * c, self.avg) + self.eps) * self.weight + self.bias


class WholeBlock(nn.Module):
    """One window at a time, so the batch dimension can carry the attention heads."""

    def __init__(self, b: Block) -> None:
        super().__init__()
        for k in ("n1", "n2", "n3", "pre", "dw", "post", "qkv", "out", "ff"):
            setattr(self, k, getattr(b, k))
        self.heads = b.heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, t, d = x.shape
        y = self.pre(self.n1(x))
        h = y[..., :d] * torch.sigmoid(y[..., d:])
        x = x + self.post(torch.nn.functional.silu(self.dw(h.transpose(1, 2)).transpose(1, 2)))
        y = self.qkv(self.n2(x))
        q, k, v = (y[..., i * d:(i + 1) * d].reshape(t, self.heads, d // self.heads).transpose(0, 1) for i in range(3))
        a = torch.bmm(torch.softmax(torch.bmm(q, k.transpose(1, 2)) * (d // self.heads) ** -0.5, -1), v)
        x = x + self.out(a.transpose(0, 1).reshape(1, t, d))
        return x + self.ff(self.n3(x))


def swap(m: nn.Module) -> None:
    for n, c in m.named_children():
        setattr(m, n, WholeNorm(c)) if isinstance(c, nn.LayerNorm) else swap(c)


def voicing(y: torch.Tensor) -> torch.Tensor:
    """Scores of the phone head [..., phones + 1] -> log odds of someone singing. Column 0 is nobody singing; the last column is the unit onset and is not used."""
    return (y[..., 1:-1] - y[..., :1]).logsumexp(-1, keepdim=True)


class BothHeads(nn.Module):
    """Merge the two output heads into one linear layer, with identical values. Kept apart, each would quantise the same input again and the graph would break in two."""

    def __init__(self, ctc: nn.Linear, head: nn.Linear) -> None:
        super().__init__()
        n = len(PHONES) + 1
        self.width = SIZE + n
        self.both = nn.Linear(ctc.in_features, 2 * self.width)
        with torch.no_grad():                 # two frames at a time, each with the pronunciation symbols first and the phones after
            for out, a, b in ((self.both.weight, ctc.weight, head.weight), (self.both.bias, ctc.bias, head.bias)):
                out.copy_(torch.cat([a[:SIZE], b[:n], a[SIZE:], b[n:]]))
        self.register_buffer("ones", torch.ones(1, n - 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.both(x).view(1, 1000, self.width)
        # same as voicing. Clip exponents above 30 to avoid overflow; frames that certain do not need the difference
        e = torch.exp(torch.clamp(y[..., SIZE + 1:self.width - 1] - y[..., SIZE:SIZE + 1], -30.0, 30.0))
        return torch.cat([y[..., :SIZE], torch.log(torch.bmm(e, self.ones))], -1)


class Phone(nn.Module):
    def __init__(self, m: Aligner, voiced: bool) -> None:
        super().__init__()
        self.stem, self.blocks, self.norm = m.stem, m.blocks, m.norm
        self.out = BothHeads(m.ctc, m.head) if voiced else m.ctc

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.stem(mel).transpose(1, 2)
        for b in self.blocks:
            x = b(x)
        return self.out(self.norm(x)).view(1, 1000, -1)


def main() -> None:
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer, get_symmetric_quantization_config
    from executorch.devtools.backend_debug import get_delegation_info
    from executorch.exir import to_edge_transform_and_lower
    from executorch.runtime import Runtime
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--float", action="store_true", help="no quantisation, for comparison")
    ap.add_argument("--plain", action="store_true", help="leave out the 'someone sings' column, as in the first two published files")
    ap.add_argument("--check", default="", help="npz: x is the int16 waveform, g the peak")
    a = ap.parse_args()
    c = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    ref = Aligner(TIERS[c["tier"]], ctc=SIZE); ref.load_state_dict(c["ema"]); ref.eval()
    m = Aligner(TIERS[c["tier"]], ctc=SIZE); m.load_state_dict(c["ema"]); m.eval()
    swap(m); m.blocks = nn.ModuleList(WholeBlock(b) for b in m.blocks)
    p = Phone(m, not a.plain).eval()
    if a.check:
        z = np.load(a.check); mel = windows(z["x"].astype(np.float32) / 32767 * float(z["g"]))
    else:
        mel = torch.randn(2, 80, 2000)
    mel = mel.contiguous()               # the mel spectrogram comes from a transpose. Without this the exported file would read its input in transposed memory order and every result would be wrong
    x = mel[:1].clone()
    assert x.is_contiguous()
    with torch.no_grad():
        phone, want = ref(mel)
        if not a.plain:
            want = torch.cat([want, voicing(phone)], -1)
        print("error of the rewritten form", float((p(x) - want[:1]).abs().max()))
    g = torch.export.export(p, (x,)).module()
    if not a.float:
        q = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True))
        g = prepare_pt2e(g, q); g(x); g = convert_pt2e(g)
    edge = to_edge_transform_and_lower(torch.export.export(g, (x,)), partitioner=[XnnpackPartitioner()])
    info = get_delegation_info(edge.exported_program().graph_module)
    df = info.get_operator_delegation_dataframe()
    left = df[(df["occurrences_in_non_delegated_graphs"] > 0) & (df["op_type"] != "Total")]
    out = pathlib.Path(a.out); out.parent.mkdir(exist_ok=True)
    out.write_bytes(edge.to_executorch().buffer)
    assert info.num_delegated_subgraphs == 1, "the graph was not taken as one piece"
    run = Runtime.get().load_program(str(out)).load_method("forward")
    got = np.concatenate([np.array(run.execute([w[None].contiguous()])[0]) for w in mel])
    if not a.plain:
        va, vb = want.numpy()[..., -1], got[..., -1]
        print(f"someone sings: mean difference {np.abs(va - vb).mean():.3f}, largest {np.abs(va - vb).max():.2f}, same sign {((va > 0) == (vb > 0)).mean():.2%}, frames with singing {(va > 0).mean():.1%}")
        assert not a.check or ((va > 0) == (vb > 0)).mean() > .98, "the exported file does not match PyTorch"          # random input proves nothing here
    lp = lambda y: torch.from_numpy(np.asarray(y, np.float32)[..., :SIZE]).log_softmax(-1).numpy()
    A, B = lp(want.numpy()), lp(got)
    same, voiced = A.argmax(-1) == B.argmax(-1), A.argmax(-1) > 2      # more than eighty percent of the frames are blank, so the total alone would hide mistakes
    print(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB, subgraphs {info.num_delegated_subgraphs}, not delegated ", ", ".join(f"{r.op_type} x{r.occurrences_in_non_delegated_graphs}" for r in left.itertuples()))
    print(f"against floating-point PyTorch: mean probability difference {np.abs(np.exp(A) - np.exp(B)).mean():.2e}, largest {np.abs(np.exp(A) - np.exp(B)).max():.3f}, same top symbol {same.mean():.2%}, among frames with a phone {same[voiced].mean():.2%}")
    if a.check:
        assert same[voiced].mean() > .95, "the exported file does not match PyTorch"
        k = 2 * FPS
        more = {} if a.plain else {"ref_v": va[:, k:-k].reshape(-1), "got_v": vb[:, k:-k].reshape(-1)}
        np.savez(out.with_suffix(".npz"), ref=A[:, k:-k].reshape(-1, SIZE), got=B[:, k:-k].reshape(-1, SIZE), **more)


if __name__ == "__main__":
    main()
