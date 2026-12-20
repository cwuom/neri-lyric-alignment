"""The training runs behind the released models, by name.

  python scripts/train/recipes.py t13               # train one model; the models it starts from have to be there
  python scripts/train/recipes.py t13 --print       # only print the command
Released: nla-t-v3.pte = t8, nla-c-v3.pte = t13. t3 and t6 teach t8, t8 teaches t9, t8 and t9 teach t13.
Further arguments are added at the end and override the recipe, for example: recipes.py t3 --steps 200 --workers 2
"""
import shlex
import subprocess
import sys

T3, T6, T8, T9 = (f"runs/{r}/last.pt" for r in ("t3", "t6", "t8", "t9"))
# keep what the models before have learned, with another share of vocals processed into slurred or electronically treated singing
KEEP = "--lr 5e-4 --club --keep-vocals --keep-zipa 0.3 --keep-weight 1.5 --effects 0.6 --slur 0.4 --kd 0.2"
RECIPES = {
    "t3": "--data data/pack1 --steps 40000 --real 0.5 --kd 1.0 --workers 9",
    "t6": "--data data/pack2 --steps 40000 --real 0.6 --kd 1.0 --club --slur 0.3 --workers 11",
    "t8": f"--data data/pack2 --steps 16000 --real 0.6 --kd 0.5 --club --lr 5e-4 --seed 5 --init {T3} --keep {T3},{T6} --effects 0.6 --slur 0.5 --workers 11",
    "t9": f"--data data/pack2 --steps 24000 --real 0.7 --seed 6 --init {T8} --keep {T8} {KEEP} --workers 11",
    "t13": f"--data data/pack3 --steps 36000 --real 0.65 --seed 11 --init {T8} --keep {T8},{T9} --keep-voice 0.5 --new-weight 1.5 --harsh 0.12 --loud 0.3 --rock 0.3 --spectrum 0.2 {KEEP} --workers 6",
}

name, *more = sys.argv[1:] or [""]
if name not in RECIPES:
    sys.exit(f"{__doc__}\nrecipes: {', '.join(RECIPES)}")
command = ["scripts/train/train.py", "--run", name, "--tier", "T", "--eval-every", "2000", *shlex.split(RECIPES[name]), *(x for x in more if x != "--print")]
print("python", shlex.join(command), flush=True)
if "--print" not in more:
    sys.exit(subprocess.run([sys.executable, "-u", *command]).returncode)
