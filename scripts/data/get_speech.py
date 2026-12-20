"""Download the spoken version paired with the singing in GTSinger (speech_fn in the metadata); its speed is close to rap. No phone labels, used only for learning from the teacher. Resumable.

  python scripts/data/get_speech.py
"""
from __future__ import annotations

import io
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

from get_gts import MS, OUT, get, items
from get_hf import local_name


def one(fn: str) -> tuple[float, str]:
    """Returns (seconds, error message)."""
    dst = OUT / local_name(fn)
    try:
        if not dst.exists():
            b = get(MS + urllib.parse.quote(fn))
            sf.info(io.BytesIO(b))                             # an incomplete WAV raises here
            dst.parent.mkdir(parents=True, exist_ok=True)
            t = dst.with_suffix(".tmp"); t.write_bytes(b); t.replace(dst)
        return sf.info(str(dst)).duration, ""
    except urllib.error.HTTPError as e:
        return 0.0, "missing" if e.code == 404 else f"{fn}: {e}"      # listed in the metadata but not in the repository, a few hundred English segments
    except Exception as e:  # noqa: BLE001 one failed segment does not affect the others
        return 0.0, f"{fn}: {type(e).__name__} {e}"


def main() -> None:
    fns = sorted({x["speech_fn"] for x in items() if x.get("speech_fn")})
    print(f"{len(fns)} segments", fns[0], flush=True)
    sec, gone, bad = 0.0, 0, []
    with ThreadPoolExecutor(16) as pool:
        for k, (s, e) in enumerate(pool.map(one, fns)):
            sec += s; gone += e == "missing"; bad += [e] if e and e != "missing" else []
            if k % 500 == 499 or k + 1 == len(fns):
                print(f"{k + 1}/{len(fns)} parts, {sec / 3600:.2f} hours, not in the repository {gone}, errors {len(bad)}", flush=True)
    print("\n".join(bad[:20]))
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
