"""Convert percent-format scripts (# %% / # %% [markdown]) into Jupyter notebooks.

Usage: .venv/bin/python -I scripts/py2nb.py notebooks/src/*.py   -> notebooks/<name>.ipynb
"""
import sys
from pathlib import Path

import nbformat

for src in map(Path, sys.argv[1:]):
    cells, kind, buf = [], None, []

    def flush():
        text = "\n".join(buf).strip("\n")
        if kind is None or not text:
            return
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = src.parent.parent / f"{src.stem}.ipynb"
    nbformat.write(nb, out)
    print(out)
