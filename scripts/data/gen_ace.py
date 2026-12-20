"""Generate whole songs from given lyrics with ACE-Step 1.5 (turbo, MIT), as training data whose lyrics are known. Only the official model files are used; the input format follows the official repository as of December 2026.

  python scripts/data/gen_ace.py <list.jsonl>
One {name, caption, bpm, lyrics, lang, seconds, seed} per line; writes data/ace/<name>.flac and list.jsonl. Existing songs are skipped, stop at any time.
The model files go to data/raw/ace/: acestep-v15-turbo, Qwen3-Embedding-0.6B and vae. Needs the extra packages of pip install -e ".[ace]".
Three stages one after the other, each loading only its own model to save GPU memory: text encoding, generation (saved as npy), decoding to sound.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch

from nla.paths import DATA, RAW

ROOT, OUT = RAW / "ace", DATA / "ace"
RATE, HOP, BATCH, DT = 48000, 1920, 2, torch.bfloat16
PROMPT = "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: 4\n- keyscale: N/A\n- duration: {} seconds\n<|endoftext|>\n"
LYRIC = "# Languages\n{}\n\n# Lyric\n{}<|endoftext|>"


def pad(xs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(map(len, xs))
    return torch.stack([torch.nn.functional.pad(x, (0, 0, 0, n - len(x))) for x in xs]), torch.tensor([[True] * len(x) + [False] * (n - len(x)) for x in xs])


def decode(vae, z: torch.Tensor, size: int = 160, lap: int = 32) -> np.ndarray:
    """Decode piece by piece, with `lap` extra frames on both sides that are cut off again, to save GPU memory. z: [1, channels, frames]"""
    out, n = [], z.shape[2]
    for a in range(0, n, size):
        lo, hi = max(0, a - lap), min(n, a + size + lap)
        y = vae.decode(z[:, :, lo:hi]).sample[0]
        out.append(y[:, (a - lo) * HOP:(min(n, a + size) - lo) * HOP].float().cpu())
    return torch.cat(out, 1).numpy()


def encode(songs: list[dict]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "Qwen3-Embedding-0.6B"); enc = AutoModel.from_pretrained(ROOT / "Qwen3-Embedding-0.6B", dtype=DT).cuda().eval()
    cond = []
    for s in songs:
        a = tok(PROMPT.format(s["caption"], s["bpm"], s["seconds"]), truncation=True, max_length=256, return_tensors="pt").input_ids.cuda()
        b = tok(LYRIC.format(s["lang"], s["lyrics"]), truncation=True, max_length=2048, return_tensors="pt").input_ids.cuda()
        cond.append((enc(input_ids=a).last_hidden_state[0].cpu(), enc.embed_tokens(b)[0].cpu()))
    return cond


def latents(songs: list[dict]) -> None:
    from transformers import AutoModel
    cond = encode(songs); torch.cuda.empty_cache()
    net = AutoModel.from_pretrained(ROOT / "acestep-v15-turbo", trust_remote_code=True, attn_implementation="sdpa", dtype=DT).cuda().eval()
    for m in net.modules():                                   # the quantiser returns 32-bit floats; convert back before the half-precision linear layer
        if hasattr(m, "project_out") and isinstance(m.project_out, torch.nn.Linear):
            m.project_out.register_forward_pre_hook(lambda mod, x: (x[0].to(mod.weight.dtype),))
    quiet = torch.load(ROOT / "acestep-v15-turbo/silence_latent.pt", weights_only=True, map_location="cuda").transpose(1, 2).to(DT)
    t0, at, total = time.perf_counter(), 0, 0
    while at < len(songs):
        group = [i for i in range(at, min(at + BATCH, len(songs))) if songs[i]["seconds"] == songs[at]["seconds"]]; at = group[-1] + 1
        b, n = len(group), songs[group[0]]["seconds"] * RATE // HOP
        (text, tm), (lyr, lm) = pad([cond[i][0] for i in group]), pad([cond[i][1] for i in group])
        z = net.generate_audio(text_hidden_states=text.cuda(), text_attention_mask=tm.cuda(), lyric_hidden_states=lyr.cuda(), lyric_attention_mask=lm.cuda(),
                               refer_audio_acoustic_hidden_states_packed=quiet[:, :750].expand(b, -1, -1), refer_audio_order_mask=torch.arange(b, device="cuda"), src_latents=quiet[:, :n].expand(b, -1, -1),
                               chunk_masks=torch.ones(b, n, 64, device="cuda", dtype=torch.bool), is_covers=torch.zeros(b, device="cuda", dtype=torch.bool), silence_latent=quiet,
                               seed=[songs[i]["seed"] for i in group], shift=3.0)["target_latents"]
        if not torch.isfinite(z).all():
            print("this batch contains non-finite values, skipped", [songs[i]["name"] for i in group], flush=True); continue
        for k, i in enumerate(group):
            np.save(OUT / f"{songs[i]['name']}.npy", z[k].float().cpu().numpy().astype(np.float16)); total += songs[i]["seconds"]
        report("generating", at, len(songs), total, t0)


def sounds(songs: list[dict]) -> None:
    from diffusers.models import AutoencoderOobleck
    vae = AutoencoderOobleck.from_pretrained(ROOT / "vae").cuda().to(DT).eval()
    t0, total = time.perf_counter(), 0

    def save(s: dict, y: np.ndarray) -> None:
        p = OUT / f"{s['name']}.part"
        sf.write(str(p), (y / max(1.0, float(np.abs(y).max()))).T, RATE, subtype="PCM_16", format="FLAC"); p.replace(OUT / f"{s['name']}.flac"); (OUT / f"{s['name']}.npy").unlink()
    with ThreadPoolExecutor(3) as pool:
        jobs = []
        for k, s in enumerate(songs, 1):
            z = torch.from_numpy(np.load(OUT / f"{s['name']}.npy")).cuda().to(DT)
            jobs.append(pool.submit(save, s, decode(vae, z.T[None]))); total += s["seconds"]
            report("decoding", k, len(songs), total, t0)
        for j in jobs:
            j.result()


def report(what: str, k: int, n: int, total: float, t0: float) -> None:
    if k % 20 < BATCH or k >= n:
        s = time.perf_counter() - t0
        print(f"{what} {k}/{n} tracks, {total / 3600:.2f} hours, {total / s:.1f} times real time, used {s / 60:.1f} minutes, peak GPU memory {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.42)           # other training may share this GPU; fail above this limit instead of crowding it out
    have = lambda s, *ext: any((OUT / f"{s['name']}.{e}").exists() for e in ext)
    songs = sorted((json.loads(l) for l in open(sys.argv[1], encoding="utf-8")), key=lambda s: s.get("order", 0))
    with torch.inference_mode():
        if todo := [s for s in songs if not have(s, "flac", "npy")]:
            latents(todo)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        sounds([s for s in songs if have(s, "npy") and not have(s, "flac")])
    (OUT / "list.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in songs if have(s, "flac")), encoding="utf-8")


if __name__ == "__main__":
    main()
