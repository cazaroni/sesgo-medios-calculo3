"""Extract article text and metadata from downloaded pages.

Usage: .venv/bin/python -I scripts/extract.py data
Reads  data/manifest.csv and data/raw/<Dn>/page.html
Writes data/texts/<Dn>.txt and data/extraction_report.csv
"""
import csv
import json
import sys
from pathlib import Path

import trafilatura

base = Path(sys.argv[1])
out_dir = base / "texts"
out_dir.mkdir(exist_ok=True)

rows = []
with open(base / "manifest.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        html_path = base / "raw" / r["Documento"] / "page.html"
        html = html_path.read_text(encoding="utf-8", errors="replace") if html_path.exists() else ""
        res = trafilatura.extract(
            html, url=r["URL"], output_format="json", with_metadata=True,
            include_comments=False, include_tables=False, favor_precision=True,
        ) if html else None
        meta = json.loads(res) if res else {}
        title = (meta.get("title") or "").strip()
        body = (meta.get("text") or "").strip()
        # The headline is part of the document: it carries much of the framing.
        text = f"{title}\n{body}" if title else body
        (out_dir / f"{r['Documento']}.txt").write_text(text, encoding="utf-8")
        rows.append({
            "Documento": r["Documento"], "Fuente": r["Fuente"],
            "Fecha": meta.get("date", ""), "Titulo": (meta.get("title") or "")[:90],
            "Palabras": len(body.split()),
        })

with open(base / "extraction_report.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

for r in rows:
    print(f"{r['Documento']:>4} {r['Fuente'][:12]:12} {r['Fecha']:10} {r['Palabras']:5}  {r['Titulo']}")
