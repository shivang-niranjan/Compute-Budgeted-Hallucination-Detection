"""Convert percent-format .py notebooks (notebooks/src/*.py) into .ipynb.

    python tools/py2nb.py            # rebuilds every notebook
    python tools/py2nb.py path.py    # one file

Cell markers: `# %%` starts a code cell, `# %% [markdown]` a markdown cell
whose lines are prefixed with `# `. Keeping the source as .py means the
notebooks are reviewable in git diffs; the .ipynb is a build artefact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "src"
OUT = ROOT / "notebooks"


def parse(text: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        lines = buf[:]
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln[1:] if ln.startswith("#") else ln for ln in lines]
        if lines:
            cells.append((kind, "\n".join(lines)))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        else:
            buf.append(line)
    flush()
    return cells


def to_ipynb(cells):
    nb_cells = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb_cells.append(cell)
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def convert(path: Path) -> Path:
    out = OUT / (path.stem + ".ipynb")
    out.write_text(json.dumps(to_ipynb(parse(path.read_text())), indent=1, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    targets = [Path(p) for p in sys.argv[1:]] or sorted(SRC.glob("*.py"))
    for t in targets:
        print("wrote", convert(t))
