"""Remove site boilerplate (teasers, promos, ad markers, author initials) from extracted texts.

Usage: .venv/bin/python -I scripts/clean.py data
Reads  data/texts/<Dn>.txt
Writes data/clean/<Dn>.txt
"""
import re
import sys
from pathlib import Path

DROP = [
    re.compile(r"^\s*lee también\b", re.I),
    re.compile(r"^\s*te puede interesar\b", re.I),
    re.compile(r"^\s*suscríbete aquí\b", re.I),
    re.compile(r"^\s*únete a nuestro canal\b", re.I),
    re.compile(r"^\s*\[publicidad\]\s*$", re.I),
    re.compile(r"^\s*[A-Za-z]{2,5}(/[A-Za-z]{2,6})?\s*$"),  # author initials: EHR, LG, bmc/apr
]

base = Path(sys.argv[1])
src, dst = base / "texts", base / "clean"
dst.mkdir(exist_ok=True)
for f in sorted(src.glob("D*.txt"), key=lambda p: int(p.stem[1:])):
    lines = f.read_text(encoding="utf-8").splitlines()
    kept = [l for l in lines if l.strip() and not any(p.search(l) for p in DROP)]
    (dst / f.name).write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"{f.stem:>4}: {len(lines) - len(kept)} lines removed")
