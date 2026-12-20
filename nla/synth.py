"""Training samples: a few a-cappella lines placed at random intervals in a 20-second window, plus random accompaniment. Vocals and accompaniment stay separate and are mixed on the GPU.

This module does not import PyTorch: on Windows every process with CUDA loaded takes one or two GB, and a dozen data processes would fill the memory.
Run directly, it is a data process: read a slot number from stdin, write a batch into shared memory, write the slot number back to stdout.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np
import soxr

from .const import FPS, FRAMES, SR, TOP, UNSURE, VOICED, WIN
from .phones import GLIDES, ID, VOWELS

LANGS = ("zh", "en", "ja", "yue")
LANG_P = {"zh": .36, "en": .36, "ja": .32, "yue": .5}                     # languages missing from the data do not count, the rest keep their proportions
CLIPS = ("gts", "m4", "ja2", "yue", "lem", "csd", "fast")
# within whole-song samples, the share of songs that have lyrics; the rest are FMA tracks without lyrics. rwc is real Japanese and English songs; for the other two see scripts/data/pack_lyr.py
LYRIC_P = {"rwc": .12, "lyr_ace": .12, "lyr_musdb": .12}
# with song_rock.npy (scripts/data/fma_rock.py), the noisier tracks are drawn this many times as often as ordinary rock
LOUDER = 2
KINDS = ("other", "hiphop", "electronic", "hard", "slurred")
KIND_P = {"other": .5, "hiphop": .25, "electronic": .25}                     # share of each genre drawn from the whole-song data
HUMMED = {ID[p] for p in ("h", "x", "l", "n", "m", "d", "t", "ɹ", "ɻ", "j", "w")}      # sounds that start hums and fillers: la, na, hey, da, oh; only a vowel may follow
VOC_SCALE = 16384            # vocals are stored as int16 with a factor of two of headroom


def is_val(name: str, permille: int = 60) -> bool:
    """The validation set is split by song title, so different techniques and singers of the same song stay on the same side."""
    return int(hashlib.sha1(name.strip().lower().encode()).hexdigest(), 16) % 1000 < permille


HELD = ("m4-Alto-2", "m4-Tenor-4")     # these two singers are kept out of training entirely, to see whether accuracy holds for a new voice. Fixed before any model was trained on M4Singer


def held(e: dict) -> bool:
    """This segment belongs to the validation set: its song title was held out, or its singer was."""
    return is_val(e["song"]) or e["singer"] in HELD


def build_index(root: pathlib.Path) -> None:
    """Turn the json labels into compact arrays. Redone only when the json has changed."""
    for n in CLIPS:
        src, dst = root / f"{n}.json", root / f"{n}.npz"
        if not src.exists() or (dst.exists() and dst.stat().st_mtime > src.stat().st_mtime):
            continue
        es = json.loads(src.read_text(encoding="utf-8"))
        if n == "fast":                                   # teacher only; the unit times are kept for evaluation and have another format
            es = [e | {"words": []} for e in es]
        ph = np.array([p for e in es for p in e["ph"]], np.float32)
        ws = np.array([w[0] for e in es for w in e["words"]], np.float32)
        np.savez(dst, off=np.array([e["off"] for e in es], np.int64), n=np.array([e["n"] for e in es], np.int64), ph=ph, ws=ws,
                 phi=np.cumsum([0] + [len(e["ph"]) for e in es]), wsi=np.cumsum([0] + [len(e["words"]) for e in es]),
                 lang=np.array([LANGS.index(e["lang"]) for e in es], np.int8), ok=np.array([n != "fast" for e in es]), singer=np.array([e["singer"] for e in es]),
                 val=np.array([held(e) for e in es]))
    for n in ("fma", "song", *LYRIC_P):
        src, dst = root / f"{n}.json", root / f"{n}.npz"
        if not src.exists() or (dst.exists() and dst.stat().st_mtime > src.stat().st_mtime):
            continue
        es = json.loads(src.read_text(encoding="utf-8"))
        np.savez(dst, off=np.array([e["off"] for e in es], np.int64), n=np.array([e["n"] for e in es], np.int64), val=np.array([e["split"] == "val" for e in es]),
                 ph=np.array([p for e in es for p in e.get("ph", [])], np.float32).reshape(-1, 3), phi=np.cumsum([0] + [len(e.get("ph", [])) for e in es]),
                 kind=np.array([KINDS.index(e.get("kind", "other")) for e in es], np.int8), track=np.unique([e["id"] for e in es], return_inverse=True)[1],
                 voiced=np.array([e.get("voiced", 0) for e in es], np.float32), good=np.array([e.get("good", 1) for e in es], np.float32))


def _read(f, off: int, n: int) -> np.ndarray:
    f.seek(off * 2)
    return np.frombuffer(f.read(n * 2), np.int16)


class Teacher:
    """Teacher output per frame, looked up by audio offset."""

    def __init__(self, root: pathlib.Path, src: str, audio: str) -> None:
        z = np.load(root / f"{src}_t.npz")
        if int(z["size"]) != (root / audio).stat().st_size:
            raise RuntimeError(f"{src} was packed again, the teacher output has to be redone")
        self.f = open(root / f"{src}_t.u8", "rb")
        self.at = {int(o): (int(p), int(n)) for o, p, n in zip(z["off"], z["pos"], z["frames"])}

    def rows(self, off: int) -> np.ndarray:
        p, n = self.at[off]
        self.f.seek(p * 2 * TOP)
        return np.frombuffer(self.f.read(n * 2 * TOP), np.uint8).reshape(n, 2 * TOP)


def place(out: np.ndarray, rows: np.ndarray, t: float, speed: float) -> None:
    """Put a piece of teacher output at second t of the window. When sped up, some frames are skipped; a skipped frame that carries a phone replaces a blank frame."""
    m = len(rows)
    f = np.arange(max(0, int(np.ceil(t * FPS))), min(FRAMES, int(t * FPS + m / speed)))
    u = (f - t * FPS) * speed + .5
    a = np.clip(u.astype(int), 0, m - 1)
    if speed > 1:
        b = np.minimum(a + 1, m - 1)
        blank = ((rows[:, :TOP] == 0) * rows[:, TOP:].astype(int)).sum(1)
        a = np.where(((u + speed).astype(int) > a + 1) & (blank[b] < blank[a]), b, a)
    out[f] = rows[a]


class Sampler:
    """real: probability of drawing a piece of a real song. Such samples only have teacher output; phones and unit onsets are marked 255.

    hard: when the accompaniment is random, the share that uses rock and metal tracks and the true MUSDB stems, where guitars and bass sit in the vocal range.
    hum: when a-cappella lines are arranged, the chance for each line to be replaced by repeated humming.
    """

    def __init__(self, root: str | pathlib.Path, split: str, seed, real: float = 0.0, hard: float = 0.0, hum: float = 0.0) -> None:
        root = pathlib.Path(root)
        self.hum = hum
        self.r = np.random.default_rng(seed)
        self.packs, self.groups, self.fast, self.real = [], {}, {}, real
        for k, n in enumerate(x for x in CLIPS if (root / f"{x}.npz").exists()):
            z = dict(np.load(root / f"{n}.npz"))
            t = Teacher(root, n, f"{n}.i16") if (root / f"{n}_t.npz").exists() else None
            if (root / f"{n}_ok.npy").exists():
                z["ok"] = np.load(root / f"{n}_ok.npy")
            if len(z["ok"]) != len(z["n"]):
                raise RuntimeError(f"{n} was packed again, the label check has to be redone")
            self.packs.append((open(root / f"{n}.i16", "rb"), z, t))
            for i in np.flatnonzero(z["val"] == (split == "val")):
                groups = self.fast if n == "fast" else self.groups
                groups.setdefault(LANGS[z["lang"][i]], {}).setdefault(str(z["singer"][i]), []).append((k, int(i)))
        z = np.load(root / "fma.npz")
        keep = z["val"] == (split == "val")
        self.fo, self.fn = z["off"][keep], z["n"][keep]
        self.inst = open(root / "fma_inst.i16", "rb")
        self.club = []                                    # accompaniments of rap and electronic music
        self.hard, self.hard_p = [], hard                 # (accompaniment file, start, length)
        if real:
            n = "song" if (root / "song.npz").exists() else "fma"
            z = np.load(root / f"{n}.npz")
            self.voc, self.song_inst, self.song_t = open(root / f"{n}_voc.i16", "rb"), open(root / f"{n}_inst.i16", "rb"), Teacher(root, n, f"{n}_voc.i16")
            use = [k for k in np.flatnonzero(z["val"] == (split == "val")) if int(z["off"][k]) in self.song_t.at and z["n"][k] > 1.2 * WIN]
            self.so, self.sn = z["off"][use], z["n"][use]
            p = np.ones(len(use))
            if n == "song":                               # fix the share of each genre first; within a genre each track is weighted by the square root of its vocal length, then its sections by length
                kind, track, voiced = z["kind"][use], z["track"][use], z["voiced"][use]
                total = np.bincount(track, voiced)[track]
                p = voiced / total * np.sqrt(np.minimum(total, 400))
                for k, name in enumerate(KINDS):
                    if (kind == k).any():
                        p[kind == k] *= KIND_P[name] / p[kind == k].sum()
                self.club = np.flatnonzero(kind > 0)
            self.sp = np.cumsum(p / p.sum())
            if hard and (root / f"{n}_rock.npy").exists():    # rock, metal and punk by real bands; the marks correspond one to one with song.json
                rock = np.load(root / f"{n}_rock.npy")
                if len(rock) != len(z["n"]):
                    raise RuntimeError("the real songs were packed again, the rock marks have to be redone")
                self.hard += [(self.song_inst, int(z["off"][k]), int(z["n"][k])) for k in use for _ in range((0, 1, LOUDER)[rock[k]])]
            self.lyric = []                               # (share, vocals, accompaniment, teacher, index)
            share = root / "lyric_p.json"                 # shares specific to this data set; without them use the ones above
            for n, p in (json.loads(share.read_text(encoding="utf-8")) if share.exists() else LYRIC_P).items():
                if not (root / f"{n}_t.npz").exists():
                    continue
                z = dict(np.load(root / f"{n}.npz"))
                w = z["n"].astype(float) if n == "rwc" else np.sqrt(z["voiced"]) * np.where(z["good"] < .15, 0, z["good"])    # songs whose lyrics mostly do not match are drawn less often or not at all
                z["use"] = np.flatnonzero((z["val"] == (split == "val")) & (w > 0)); z["cum"] = np.cumsum(w[z["use"]] / max(w[z["use"]].sum(), 1e-9))
                if not len(z["use"]):
                    continue
                if hard and n == "lyr_musdb":
                    f = open(root / f"{n}_inst.i16", "rb")
                    self.hard += [(f, int(z["off"][k]), int(z["n"][k])) for k in z["use"] if z["n"][k] > WIN]
                self.lyric.append((p, open(root / f"{n}_voc.i16", "rb"), open(root / f"{n}_inst.i16", "rb"), Teacher(root, n, f"{n}_voc.i16"), z))

    def speed(self) -> float:
        q = self.r.random()
        if self.fast and q > .9:                          # sped-up and slowed-down versions, pitch changes along
            return float(self.r.uniform(1.19, 1.38) if q > .93 else self.r.uniform(.72, .84))
        return 1.0 if q < .3 else float(np.exp(self.r.uniform(np.log(.84), np.log(1.19))))

    def backing(self, club: bool = False) -> np.ndarray:
        if club and len(self.club):
            j = self.club[self.r.integers(len(self.club))]
            return _read(self.song_inst, int(self.so[j]) + int(self.r.integers(0, int(self.sn[j]) - WIN + 1)), WIN).copy()
        if self.hard and self.r.random() < self.hard_p:
            f, off, n = self.hard[self.r.integers(len(self.hard))]
            return _read(f, off + int(self.r.integers(0, n - WIN + 1)), WIN).copy()
        out, k = np.zeros(WIN, np.int16), 0
        while k < WIN:
            j = self.r.integers(len(self.fo))
            n = min(WIN - k, int(self.fn[j]))
            out[k:k + n] = _read(self.inst, int(self.fo[j]) + int(self.r.integers(0, int(self.fn[j]) - n + 1)), n)
            k += n
        return out

    def syllables(self, pool: list) -> list[tuple[np.ndarray, np.ndarray]]:
        """Find one or two syllables fit for humming in this singer's a-cappella recordings; returns (sound, teacher output). The teacher must have heard them clearly, as no more than three symbols."""
        r, found = self.r, []
        want = int(r.integers(1, 4))
        for _ in range(16):
            k, i = pool[r.integers(len(pool))]
            f, z, teacher = self.packs[k]
            if teacher is None or not z["ok"][i]:
                continue
            ph, ws = z["ph"][z["phi"][i]:z["phi"][i + 1]], z["ws"][z["wsi"][i]:z["wsi"][i + 1]]
            rows, total = teacher.rows(int(z["off"][i])), int(z["n"][i]) / SR
            for j in r.permutation(len(ws))[:8]:
                a, b = float(ws[j]), float(ws[j + 1]) if j + 1 < len(ws) else total
                inside = ph[(ph[:, 1] < b - .01) & (ph[:, 2] > a + .01)]
                kinds = inside[:, 0].astype(int).tolist()
                if not kinds or kinds[-1] not in VOWELS | GLIDES or any(x not in VOWELS | GLIDES for x in kinds[1:]) or kinds[0] not in VOWELS | GLIDES | HUMMED:
                    continue
                b = min(b, float(inside[:, 2].max()), a + 1.2)
                u, v = int(round(a * FPS)), int(round(b * FPS))
                q = rows[u:v]
                heard = np.flatnonzero((q[:, 0] > 2) & (q[:, TOP] > 127))
                if b - a < .22 or not len(heard) or len(set(q[heard, 0])) > 3:
                    continue
                x = _read(f, int(z["off"][i]) + u * SR // FPS, (v - u) * SR // FPS).astype(np.float32) / 32768
                if (loud := np.sqrt(np.mean(x ** 2))) < 1e-3:
                    continue
                found.append((x * .08 / loud, q))
                break
            if len(found) == want:
                break
        return found

    def vocalise(self, notes: list, t: float, voc: np.ndarray, lab: np.ndarray, tea: np.ndarray) -> float:
        """Sing one or two syllables over and over at changing pitch, write them into the window and return the time they end. In lyrics this is "ah oh ah", which the old model mostly misses, so it is marked as learn-from-teacher."""
        r = self.r
        gap, key = 0.0 if r.random() < .6 else float(r.uniform(.05, .4)), int(r.integers(-3, 4))
        for j in range(int(r.integers(3, 11))):
            x, q = notes[j % len(notes)] if r.random() < .85 else notes[r.integers(len(notes))]
            speed = float(2 ** ((key + r.integers(-3, 4)) / 12))
            last = int(np.flatnonzero((q[:, 0] > 2) & (q[:, TOP] > 127)).max())
            n = int(r.integers(min(max(last + 4, 10), len(q)), len(q) + 1))          # may be sung shorter, but the frames that can be heard clearly must stay
            y = soxr.resample(x[:n * SR // FPS], SR * speed, SR, quality="LQ")
            u = np.arange(len(y)) / SR                                               # pitch and loudness differ every time, so it does not sound like the same clip replayed
            bend = r.uniform(.0, .0012) * np.sin(6.283 * (r.uniform(4, 6.5) * u + r.random())) + r.normal(0, .004) * np.sin(3.1416 * u / max(u[-1], .1))
            y = np.interp(u + bend, u, y).astype(np.float32) * 10 ** ((r.normal(0, 1.5) + r.uniform(-5, 3) * u / max(u[-1], .1)) / 20)
            m = min(len(y) // 4, int(SR * r.uniform(.01, .04)))
            y[:m] *= np.linspace(0, 1, m); y[-m:] *= np.linspace(1, 0, m)
            s = int(round(t * SR)); a, b = max(0, s), min(WIN, s + len(y))
            if b > a:
                voc[a:b] += y[a - s:b - s]
                place(tea, q[:n], t, speed)
                lab[max(0, int(round(t * FPS))):max(0, int(round((t + len(y) / SR) * FPS)))] = VOICED
            t += len(y) / SR + gap * float(r.uniform(.6, 1.4))
        return t

    def song(self) -> tuple[np.ndarray, ...]:
        """Real songs: vocals and accompaniment of the same passage change speed together; seventy percent keep their original accompaniment."""
        r = self.r
        voc_f, inst_f, teacher, marks = self.voc, self.song_inst, self.song_t, None
        q = r.random()
        for p, *pack in self.lyric:
            if (q := q - p) < 0:
                voc_f, inst_f, teacher, z = pack
                j = int(z["use"][min(len(z["use"]) - 1, np.searchsorted(z["cum"], r.random()))])
                off, size, marks = int(z["off"][j]), int(z["n"][j]), z["ph"][z["phi"][j]:z["phi"][j + 1]]
                break
        else:
            j = int(np.searchsorted(self.sp, r.random()))
            off, size = int(self.so[j]), int(self.sn[j])
        speed = self.speed()
        need = int(np.ceil(WIN * speed)) + 64
        s = int(r.integers(0, max(1, size - need)))
        def get(f):
            x = _read(f, off + s, min(need, size - s)).astype(np.float32) / 32768
            if speed != 1.0:
                x = soxr.resample(x, SR * speed, SR, quality="LQ")
            return np.pad(x[:WIN], (0, max(0, WIN - len(x))))
        voc = get(voc_f)
        voc *= .08 / (np.sqrt(np.mean(voc[np.abs(voc) > 1e-4] ** 2)) + 1e-6 if (np.abs(voc) > 1e-4).any() else 1)
        inst = np.clip(np.round(get(inst_f) * 32767), -32768, 32767).astype(np.int16) if r.random() < .7 else self.backing()
        tea = np.zeros((FRAMES, 2 * TOP), np.uint8)
        place(tea, teacher.rows(off), -s / SR / speed, speed)
        lab = np.full(FRAMES, UNSURE, np.uint8)
        if marks is not None:
            for q, a, b in marks:
                lab[max(0, int(round((a - s / SR) / speed * FPS))):max(0, int(round((b - s / SR) / speed * FPS)))] = int(q)
        if self.fast and r.random() < .1:
            stutter(r, voc, inst if r.random() < .5 else None, tea, lab)
        lab[0] = UNSURE                                   # training recognises "already a finished mix, add no more reverb" from the first frame
        return voc, inst, lab, np.zeros(FRAMES, np.float32), tea

    def sample(self) -> tuple[np.ndarray, ...]:
        """(vocals float32 [WIN], accompaniment int16 [WIN], phones [FRAMES], unit onsets 0..1 [FRAMES], teacher [FRAMES, 2 * TOP])"""
        r = self.r
        if self.real and r.random() < self.real:
            return self.song()
        rap = bool(self.fast) and r.random() < .35
        groups = self.fast if rap else self.groups
        langs = [l for l in LANG_P if l in groups]
        w = np.array([LANG_P[l] for l in langs])
        g = groups[langs[r.choice(len(langs), p=w / w.sum())]]
        names = list(g)                                   # singers are drawn by the square root of their number of segments, so the smaller group is not drowned out
        w = np.sqrt([len(g[n]) for n in names])
        pool = g[names[r.choice(len(names), p=w / w.sum())]]
        voc, lab, ons = np.zeros(WIN, np.float32), np.zeros(FRAMES, np.uint8), np.zeros(FRAMES, np.float32)
        tea = np.zeros((FRAMES, 2 * TOP), np.uint8)
        if self.packs[pool[0][0]][2]:
            tea[:, TOP] = 255                             # no singing between lines, the teacher should output blanks
        t = -r.uniform(0, 6) if r.random() < .5 else r.uniform(0, 3)          # half of the samples start in the middle of a line
        speed = self.speed()
        while t < 19.5:
            if self.hum and r.random() < self.hum and (notes := self.syllables(pool)):
                t = self.vocalise(notes, t, voc, lab, tea) + r.exponential(.4)
                continue
            k, i = pool[r.integers(len(pool))]
            f, z, tch = self.packs[k]
            x = _read(f, int(z["off"][i]), int(z["n"][i])).astype(np.float32) / 32768
            if speed != 1.0:                              # the speed change also shifts pitch and timbre, like a different person
                x = soxr.resample(x, SR * speed, SR, quality="LQ")
            x *= .08 * 10 ** (r.normal(0, 2) / 20) / (np.sqrt(np.mean(x ** 2)) + 1e-6)
            s = int(round(t * SR))
            a, b = max(0, s), min(WIN, s + len(x))
            if b > a:
                voc[a:b] += x[a - s:b - s]
            if tch:
                place(tea, tch.rows(int(z["off"][i])), t, speed)
            if not z["ok"][i]:                            # bad label: this segment gets no label and only learns from the teacher
                lab[max(0, int(round(t * FPS))):max(0, int(round((t + len(x) / SR) * FPS)))] = 255
                t += len(x) / SR + r.exponential(.15 if rap else .4)
                continue
            ph = z["ph"][z["phi"][i]:z["phi"][i + 1]]
            st = np.clip(np.round((ph[:, 1] / speed + t) * FPS), 0, FRAMES).astype(int)
            en = np.clip(np.round((ph[:, 2] / speed + t) * FPS), 0, FRAMES).astype(int)
            for q, u, v in zip(ph[:, 0].astype(int), st, en):
                lab[u:v] = q
            p = (z["ws"][z["wsi"][i]:z["wsi"][i + 1]] / speed + t) * FPS
            p = p[(p >= 0) & (p < FRAMES - 1)]
            lo = p.astype(int)
            np.maximum.at(ons, lo, 1 - (p - lo)); np.maximum.at(ons, lo + 1, p - lo)
            t += len(x) / SR + (r.exponential(.4) if r.random() < .75 else r.uniform(1, 8))
        return voc, self.backing(rap and r.random() < .7), lab, ons, tea


def stutter(r: np.random.Generator, voc: np.ndarray, inst: np.ndarray | None, tea: np.ndarray, lab: np.ndarray) -> None:
    """Chopped repeats: play a short piece of vocals several times over what follows; teacher output and labels move along."""
    hop = SR // FPS
    for _ in range(int(r.integers(1, 5))):
        n, k = int(r.integers(5, 26)), int(r.integers(2, 7))              # 0.1 to 0.5 seconds, played 2 to 6 times
        a = int(r.integers(0, FRAMES - n * k))
        for x, h in ((voc, hop), (tea, 1), (lab, 1)) + (((inst, hop),) if inst is not None else ()):
            x[a * h:(a + n * k) * h] = np.concatenate([x[a * h:(a + n) * h]] * k)


SAMPLE_BYTES = WIN * 4 + FRAMES * (2 + 2 * TOP)


def slot_views(buf, batch: int, slot: int):
    """Views of the five arrays in one slot."""
    o = slot * batch * SAMPLE_BYTES
    v = np.ndarray((batch, WIN), np.int16, buf, o); o += v.nbytes
    i = np.ndarray((batch, WIN), np.int16, buf, o); o += i.nbytes
    l = np.ndarray((batch, FRAMES), np.uint8, buf, o); o += l.nbytes
    s = np.ndarray((batch, FRAMES), np.uint8, buf, o); o += s.nbytes
    return v, i, l, s, np.ndarray((batch, FRAMES, 2 * TOP), np.uint8, buf, o)


def fill(s: Sampler, views) -> None:
    v, i, l, o, t = views
    for k in range(len(v)):
        a, b, c, d, t[k] = s.sample()
        v[k] = np.clip(np.round(a * VOC_SCALE), -32768, 32767); i[k] = b; l[k] = c; o[k] = np.round(d * 255)


def main() -> None:
    from multiprocessing import shared_memory

    root, split, seed, worker, batch, name, real, hard, hum = sys.argv[1:10]
    shm = shared_memory.SharedMemory(name=name)
    s = Sampler(root, split, [int(seed), int(worker)], float(real), float(hard), float(hum))
    for line in sys.stdin:                                # when the training process exits, stdin closes and the loop ends by itself
        fill(s, slot_views(shm.buf, int(batch), int(line)))
        sys.stdout.write(line); sys.stdout.flush()


if __name__ == "__main__":
    main()
