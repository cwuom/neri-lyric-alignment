"""The ZIPA symbol table, and lyrics -> symbol ids. The output head that learns from ZIPA uses the same ids."""
from __future__ import annotations

import pathlib

from .g2p import line_phones
from .paths import ZIPA

SIZE = 127
SUB = {"ɡ": "g", "ɝ": "ɜɹ"}


def vocab(path: str | pathlib.Path = ZIPA / "tokens.txt") -> dict[str, int]:
    return {l.split()[0]: int(l.split()[1]) for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if l.strip()}


def line_units(line: list[dict], lang: str, voc: dict[str, int], miss: dict[str, int] | None = None) -> list[list[int]]:
    row = []
    for p in line_phones(line, lang):
        q = [y for x in p for y in SUB.get(x, x)]
        if miss is not None:
            for y in q:
                if y not in voc:
                    miss[y] = miss.get(y, 0) + 1
        row.append([voc[y] for y in q if y in voc])
    return row
