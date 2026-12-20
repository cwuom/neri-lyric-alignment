"""Train the alignment model. Can be interrupted: running the same name again continues from the last checkpoint; put a file called STOP in runs/<name>/ to stop gracefully.

  python scripts/train/train.py --run t_probe --tier T --steps 600      # short run to measure speed
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

from nla.augment import club, harsh, level, mix, pump, reverb, slur, solo, spec_aug
from nla.const import VOICED
from nla.data import Loader, fixed_batches
from nla.losses import VocalSpectrum, distill, keep_close, losses, sung_logit, zipa_logp
from nla.misplace import misplace_loss
from nla.whole import lost, whole_loss
from nla.model import TIERS, Aligner, Mel
from nla.paths import PACK
from nla.phones import PHONES
from nla.zipa import SIZE


@torch.no_grad()
def validate(model, mel, batches, songs, dev) -> dict:
    model.eval()
    g = torch.Generator(dev).manual_seed(0)
    ok = n = okv = nv = 0
    ce = 0.0
    extra = {}
    for db, tail in ((0.0, ""), (-8.0, "_loud")) if songs else ():     # real songs: among frames where the teacher is sure of a phone, the share where the student picks the same symbol; checked again with loud accompaniment
        kd, hit, tot = 0.0, 0, 0
        for v, i, _, _, tid, tp in songs:
            with torch.autocast("cuda", torch.bfloat16):
                z = model(mel(mix(v.to(dev), i.to(dev), g, db).float()))[1]
            tid, tp = tid.to(dev), tp.to(dev)
            kd += distill(z, tid, tp).item()
            m = (tid[..., 0] > 2) & (tp[..., 0] > .5)
            hit += (z.argmax(-1) == tid[..., 0])[m].sum().item(); tot += m.sum().item()
        extra |= {f"val_kd{tail}": round(kd / len(songs), 4), f"val_hit{tail}": round(hit / tot, 4)}
    for v, i, lab, ons, _, _ in batches:
        v, i, lab, ons = (x.to(dev) for x in (v, i, lab, ons))
        with torch.autocast("cuda", torch.bfloat16):
            y = model(mel(mix(v, i, g, 0.0).float()))
        y = y[0] if isinstance(y, tuple) else y
        p = y[..., :-1].argmax(-1)
        h = p == lab
        k = lab < VOICED; kv = k & (lab > 0)
        ok += h[k].sum().item(); n += k.sum().item()
        okv += h[kv].sum().item(); nv += kv.sum().item()
        ce += losses(y, lab, ons)[0].item()
    model.train()
    return {"val_ce": round(ce / len(batches), 4), "val_acc": round(ok / n, 4), "val_acc_voice": round(okv / nv, 4)} | extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tier", default="T", choices=list(TIERS))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--drop", type=float, default=.1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default=str(PACK), help="folder with the packed data, default NLA_PACK")
    ap.add_argument("--real", type=float, default=0.0, help="share of samples from real songs")
    ap.add_argument("--club", action="store_true", help="add vocal effects common in rap and electronic music")
    ap.add_argument("--slur", type=float, default=0.0, help="share of vocals made to sound slurred")
    ap.add_argument("--harsh", type=float, default=0.0, help="share of vocals made to sound shouted or screamed")
    ap.add_argument("--loud", type=float, default=0.0, help="share of samples where the accompaniment is 4 to 12 dB louder than the vocals; the louder it is, the less the old model's opinion of the mix counts")
    ap.add_argument("--rock", type=float, default=0.0, help="share of random accompaniments taken from rock and metal")
    ap.add_argument("--spectrum", type=float, default=0.0, help="loss weight for predicting the mel spectrogram of the isolated vocals, 0 disables it")
    ap.add_argument("--rest", action="store_true", help="also learn what lies outside the teacher's top four")
    ap.add_argument("--init", default="", help="start from the weights of this checkpoint instead of from scratch")
    ap.add_argument("--keep", default="", help="checkpoints of old models, comma separated; they hear the sound without effects and the student has to agree with their combined opinion")
    ap.add_argument("--keep-vocals", action="store_true", help="the old models hear both the mix and the isolated vocals, and the two opinions are combined")
    ap.add_argument("--keep-zipa", type=float, default=0.0, help="share of ZIPA in the combined opinion")
    ap.add_argument("--keep-voice", type=float, default=0.0, help="where there are no phone labels, learn whether someone is singing from the first old model, which hears the isolated vocals")
    ap.add_argument("--keep-weight", type=float, default=1.0)
    ap.add_argument("--new-weight", type=float, default=0.0, help="extra weight for learning from the teacher on Cantonese and RWC, replacing the keep loss that is not applied to them")
    ap.add_argument("--effects", type=float, default=1.0, help="share of samples that may get slurring and vocal effects; the others stay as they are")
    ap.add_argument("--hum", type=float, default=0.0, help="when arranging a-cappella lines, the chance for each line to become repeated humming")
    ap.add_argument("--misplace", type=float, default=0.0, help="loss weight for not giving high scores to lyrics put in the wrong place, without lowering them in the right place")
    ap.add_argument("--whole", type=float, default=0.0, help="weight of the loss that makes the total score of the correct placement beat every misplaced arrangement")
    ap.add_argument("--whole-boost", type=float, default=0.0, help="extra score per frame for misplaced symbols; long notes collect a lot of it, normally unused")
    ap.add_argument("--misplace-hard", action="store_true", help="search the whole window for the most convincing wrong place instead of picking one at random")
    ap.add_argument("--misplace-words", action="store_true", help="also do not give high scores to a short word put right before or after its own position")
    ap.add_argument("--kd", type=float, default=0.0, help="loss weight for learning from ZIPA, 0 disables it")
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    out = pathlib.Path("runs") / a.run; out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a)), encoding="utf-8")
    torch.manual_seed(a.seed)
    heads = SIZE if a.kd else 0
    model = Aligner(TIERS[a.tier], a.drop, heads).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)["ema"])
    old = []
    for path in filter(None, a.keep.split(",")):
        c = torch.load(path, map_location=dev, weights_only=True)
        m = Aligner(TIERS[c["tier"]], ctc=heads).to(dev).eval().requires_grad_(False); m.load_state_dict(c["ema"]); old.append(m)
    mel = Mel().to(dev)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    spectrum = VocalSpectrum(model).to(dev) if a.spectrum else None
    params = [*model.parameters(), *(spectrum.parameters() if spectrum else ())]
    opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim > 1], "weight_decay": .02}, {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0}],
                            lr=a.lr, betas=(.9, .98), fused=True)
    warm = min(1000, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, .5 * (1 + math.cos(math.pi * min(1, s / a.steps))) * .98 + .02))
    step = 0
    ck = out / "last.pt"
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=True)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); ema = c["ema"]; step = c["step"]
        if spectrum:
            spectrum.load_state_dict(c["spectrum"])
        print("continuing at step", step, "", flush=True)
    # share of time taken by each phone in the training samples, subtracted from the model output when aligning
    cnt = torch.full((len(PHONES),), 50.)
    for _, _, lab, *_ in fixed_batches(a.data, "train", 777, 512, 64):
        cnt += torch.bincount(lab[lab < VOICED], minlength=len(PHONES))
    prior = (cnt / cnt.sum()).log()
    val = fixed_batches(a.data, "val", 12345, 384, 64)
    songs = fixed_batches(a.data, "val", 54321, 128, 64, real=1.0) if a.kd else []
    it = Loader(a.data, "train", a.seed * 100003 + step, a.batch, a.workers, dev, real=a.real, hard=a.rock, hum=a.hum)
    g = torch.Generator(dev).manual_seed(a.seed + step)
    run = torch.compile(model) if sys.platform != "win32" else model
    t0 = time.perf_counter(); wait = 0.0; acc = torch.zeros(8, device=dev); mark = step
    swap = Aligner(TIERS[a.tier], ctc=heads).to(dev)
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    def save() -> None:
        torch.save({"model": model.state_dict(), "ema": ema, "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "tier": a.tier, "prior": prior} | ({"spectrum": spectrum.state_dict()} if spectrum else {}), out / "last.tmp")
        (out / "last.tmp").replace(ck)

    while step < a.steps:
        t = time.perf_counter()
        v, i, lab, ons, tid, tp = next(it)
        wait += time.perf_counter() - t
        with torch.no_grad():
            dry, raw = (lab[:, :1] != 255).float(), v.float()
            change = torch.rand(len(v), 1, device=dev, generator=g) < a.effects
            if a.slur:
                v = torch.where(change, slur(raw, g, a.slur), raw)
            if a.harsh:
                v = torch.where(change & (v == raw).all(1, keepdim=True), harsh(v, g, a.harsh), v)       # slurring and shouting are not combined
            same = g.get_state()
            v = reverb(v, g, dry)
            if a.club:
                v = torch.where(change, club(v, g), v)
            db = level(len(v), g, a.loud)
            after = g.get_state()
            m = mix(v, i, g, db=db)
            alone = mel(solo(v).float()) if spectrum else None
            # where "someone is singing" is marked, the teacher was constrained by the lyrics and the old model never learned this, so agreement is not required there; the rest of the same passage works as usual
            new = F.max_pool1d((lab == VOICED)[:, None].float(), 13, 1, 6)[:, 0] > 0
            target = truth = None
            if old:                                         # same reverb and level as the student gets, only without slurring and effects
                done = g.get_state(); g.set_state(same)
                clean = reverb(raw, g, dry); g.set_state(after)
                with torch.autocast("cuda", torch.bfloat16):
                    # once the accompaniment covers the vocals, the old model is mostly wrong about the mix: from vocals 5 dB lower on, trust only what it hears in the isolated vocals
                    both = ((db + 5) / 6).clamp(0, 1)[..., None] if a.loud and a.keep_vocals else torch.ones_like(db)[..., None]
                    heard = [(both, mel(mix(clean, i, g, db=db).float()))] + ([(torch.ones_like(both), mel(solo(clean).float()))] if a.keep_vocals else [])
                    said = [(w, [o(h) for o in old]) for w, h in heard]; total = sum(w for w, _ in heard)
                    target = sum(w * y[1].float().log_softmax(-1) for w, ys in said for y in ys) / (len(old) * total)
                    voice = (sum(w[..., 0] * sung_logit(ys[0][0]) for w, ys in said) / total[..., 0]).sigmoid()
                if a.keep_zipa:
                    z4, known = zipa_logp(tid, tp, heads)
                    target = torch.where(known[..., None], a.keep_zipa * z4 + (1 - a.keep_zipa) * target, target)
                    truth = torch.where((known & new)[..., None], z4, target)
                g.set_state(done)
            if a.club:
                m = torch.where(change, pump(m, g), m)
            x = spec_aug(mel(m.float()), g)
        with torch.autocast("cuda", torch.bfloat16):
            y = run(x)
            spec = spectrum(alone) if spectrum else torch.zeros((), device=dev)
        y, z = y if heads else (y, None)
        ce, bce = losses(y, lab, ons, a.keep_voice > 0)
        vo = torch.zeros((), device=dev)
        if a.keep_voice:
            free = lab >= VOICED
            vo = (F.binary_cross_entropy_with_logits(sung_logit(y), voice, reduction="none") * free).sum() / free.sum().clamp_min(1)
        kd = distill(z, tid, tp, a.rest) if heads else torch.zeros((), device=dev)
        hold = keep_close(z, target, ~new) if old else torch.zeros((), device=dev)
        fresh = distill(z, tid, tp, a.rest, new) if heads and a.new_weight and new.any() else torch.zeros((), device=dev)
        off = on = torch.zeros((), device=dev)
        if a.misplace and step % 2 == 0:                    # finding the path goes frame by frame, so do it every other step with double weight
            off, on = (2 * x for x in misplace_loss(z, target if truth is None else truth, g, words=a.misplace_words, hard=a.misplace_hard))
        if a.whole and step % 2 == 0:                       # runs on the CPU, so do half a batch every other step with double weight
            half = slice(step // 2 % 2, None, 2)
            off = 2 * whole_loss(z[half], (target if truth is None else truth)[half], a.whole_boost)
        if a.whole and step % 100 == 2:                     # how hard the new loss pushes the output relative to the others; too small does nothing, above 1 needs care
            pull = lambda l: torch.autograd.grad(l, z, retain_graph=True)[0].float().norm()
            force = (pull(a.whole * off) / pull(a.kd * kd + a.keep_weight * hold + a.new_weight * fresh).clamp_min(1e-9)).item()
        (a.misplace * (off + on) + a.whole * off + ce + .5 * bce + a.kd * kd + a.keep_weight * hold + a.new_weight * fresh + a.spectrum * spec + a.keep_voice * vo).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        step += 1
        acc += torch.stack([ce.detach(), bce.detach(), kd.detach(), hold.detach(), spec.detach(), vo.detach(), off.detach(), on.detach()])
        d = min(.999, (1 + step) / (10 + step))
        with torch.no_grad():
            sd = model.state_dict()
            fl = [k for k in ema if ema[k].is_floating_point()]
            torch._foreach_lerp_([ema[k] for k in fl], [sd[k] for k in fl], 1 - d)
        if step % 100 == 0 or step == a.steps:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            r = {"step": step, "ce": round(acc[0].item() / (step - mark), 4), "onset": round(acc[1].item() / (step - mark), 4), "kd": round(acc[2].item() / (step - mark), 4), "keep": round(acc[3].item() / (step - mark), 4), "spec": round(acc[4].item() / (step - mark), 4), "voice": round(acc[5].item() / (step - mark), 4), "off": round(acc[6].item() / (step - mark), 4), "on": round(acc[7].item() / (step - mark), 4), "lr": round(sched.get_last_lr()[0], 6),
                 "step_per_s": round((step - mark) / dt, 2), "wait": round(wait / dt, 3), "vram": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            if a.whole:
                r["force"] = round(force, 3); r["lost"] = f"{lost[0]}/{lost[1]}"
            if not math.isfinite(r["ce"]):
                raise SystemExit("the loss is not finite, stopping")
            if step % a.eval_every == 0 or step == a.steps:
                swap.load_state_dict(ema)
                r |= validate(swap, mel, val, songs, dev)
                save()
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
            acc.zero_(); mark = step; wait = 0.0; t0 = time.perf_counter()
            if (out / "STOP").exists():
                (out / "STOP").unlink(); save(); print("stop signal received, saved", flush=True)
                return
    print("done", flush=True)


if __name__ == "__main__":
    main()
