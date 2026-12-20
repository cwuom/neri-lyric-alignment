"""All exams of one model, one after the other.

  python scripts/eval/run_exams.py runs/t13/last.pt exams/t13 [only these, e.g. fresh mus6]
The exams are always built from data/pack1 and data/pack3, whatever the model was trained on, so that results stay comparable.
"""
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
EXAMS = {
    "fresh": ("exam.py", "pack1", "--fresh"),                          # 58 songs never used for tuning, vocals 2 dB below the accompaniment
    "mix8": ("exam.py", "pack1", "--fresh", "--snr", "-8"),            # the a-cappella songs of it again, under louder accompaniment
    "mix11": ("exam.py", "pack1", "--fresh", "--snr", "-11"),
    "slur": ("eval_slur.py", "pack1"),                                 # slurred singing
    "mus": ("exam.py", "pack1", "--musdb"),                            # real songs of the MUSDB18 test set, and with louder accompaniment
    "mus3": ("exam.py", "pack1", "--musdb", "--louder", "3"),
    "mus6": ("exam.py", "pack1", "--musdb", "--louder", "6"),
    "mus9": ("exam.py", "pack1", "--musdb", "--louder", "9"),
    "jam": ("exam.py", "pack1", "--jam"),                              # for scripts/eval/jam20.py
    "languages": ("exam_languages.py", "pack3"),                       # Cantonese, Mandarin, real Japanese and English songs
    "ends": ("exam_ends.py", "pack3", "--fresh"),                      # for scripts/eval/word_ends.py
}

ckpt, out, only = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3:]
for name, (script, pack, *opt) in EXAMS.items():
    if not only or name in only:
        print("==", name, flush=True)
        where = ["--dump", str(out / name)] if script == "eval_slur.py" else [str(out / name)]
        subprocess.run([sys.executable, "-u", str(HERE / script), ckpt, *where, *opt], check=True, env=os.environ | {"NLA_PACK": f"data/{pack}"})
