"""Every folder outside the code. Each one can be moved with an environment variable; relative paths start at the folder the command is run in, normally the root of the repository."""
import os
import pathlib


def _folder(name: str, default: str) -> pathlib.Path:
    return pathlib.Path(os.environ.get(name, default))


DATA = pathlib.Path("data")                        # test sets and everything the scripts write; may be a link to another disk
RAW = DATA / "raw"                                 # downloads, one folder per source, see docs/data.md

# Where the packed data lives. Point this environment variable at a new folder to switch data sets without overwriting the one in use
PACK = _folder("NLA_PACK", "data/pack1")
FMA = _folder("NLA_FMA", "data/fma")               # FMA audio, separated vocals and their lists
MUSDB = _folder("NLA_MUSDB", "data/musdb18hq")     # MUSDB18-HQ with its train and test folders
ZIPA = _folder("NLA_ZIPA", "models/zipa-small")    # the teacher: model.fp16.onnx and tokens.txt
