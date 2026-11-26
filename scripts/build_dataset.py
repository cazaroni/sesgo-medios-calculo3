"""Build the project dataset from the cleaned article texts.

Usage: .venv/bin/python -I scripts/build_dataset.py data

Writes
  data/datos_proyecto.csv          Documento, Fuente, Título, <12 term counts>  (same layout as the professor's file)
  data/metadatos.csv               Documento, Fuente, Evento, Enfoque, Fecha, URL
  data/caracteristicas_texto.csv   word / sentence / distinct-word counts for Bloque III
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from terms import strip_accents, tokens  # noqa: E402

# Context rules: a match counts only if keep(prev, nxt) is True, where prev / nxt are the
# accent-stripped tokens before / after the match (nearest first). They remove proper names
# (party, coalition and office names) and literal senses that are not political framing.
def not_coalition_name(prev, nxt):      # "Sigamos Haciendo Historia", "Juntos Haremos Historia"
    return not (prev[:1] and prev[0] in {"haciendo", "hacemos", "haremos"}
                and prev[1:2] and prev[1] in {"sigamos", "juntos"})


def not_office_title(prev, nxt):        # "Comités de Defensa de la Cuarta Transformación / 4T"
    return "defensa" not in prev[:4]


def political_pueblo(prev, nxt):        # "el/al/del/nuestro pueblo"; not "su pueblo natal", "fiesta de pueblo"
    return prev[:1] != [] and prev[0] in {"el", "al", "del", "nuestro"} and nxt[:1] != ["natal"]


def not_party_or_office(prev, nxt):     # "Movimiento Ciudadano", "Atención Ciudadana"
    return not (prev[:1] and prev[0] in {"movimiento", "atencion"})


def not_ine_office(prev, nxt):          # "Unidad Técnica de Fiscalización"
    return nxt[:1] != ["tecnica"]


# The 12 framing terms: (family regex over accent-stripped tokens, context rule or None).
TERMINOS = {
    "triunfo":        (r"triunf\w*|victori\w*|gan(o|a|an|ar|arle|aron|amos|ado|ada|ador|adora|adores|adoras|ara|aran|aria|ariamos)", None),
    "historia":       (r"histori\w*", not_coalition_name),
    "pueblo":         (r"pueblo", political_pueblo),
    "transformación": (r"transformacion\w*|4t", not_office_title),
    "unidad":         (r"unidad", not_ine_office),
    "esperanza":      (r"esperanz\w*", None),
    "democracia":     (r"democra\w*", None),
    "ciudadanos":     (r"ciudadan\w*", not_party_or_office),
    "mentira":        (r"menti(ra|ras|r|roso|rosa|rosos|rosas)|calumni\w*", None),
    "inseguridad":    (r"insegur\w*|violen\w*|crimen|criminal\w*|delincuen\w*", None),
    "corrupción":     (r"corrup\w*|fraude\w*|fraudulent\w*", None),
    "privatización":  (r"privatiz\w*", None),
}


def count_term(plain, pattern, rule):
    rx = re.compile(pattern)
    n = 0
    for i, t in enumerate(plain):
        if rx.fullmatch(t):
            prev = plain[max(0, i - 4):i][::-1]
            nxt = plain[i + 1:i + 3]
            if rule is None or rule(prev, nxt):
                n += 1
    return n

# A sentence ends at . ! ? or … followed by whitespace / closing quote, or at a line break
# (headlines and list items have no final period).
SENT_SPLIT = re.compile(r"(?<=[.!?…])[\"”»']?\s+|\n+")


def sentences(text: str) -> list[str]:
    return [s for s in SENT_SPLIT.split(text) if tokens(s)]


base = Path(sys.argv[1])
manifest = list(csv.DictReader(open(base / "manifest.csv", encoding="utf-8")))
report = {r["Documento"]: r for r in csv.DictReader(open(base / "extraction_report.csv", encoding="utf-8"))}

datos, meta, carac = [], [], []
for r in manifest:
    d = r["Documento"]
    text = (base / "clean" / f"{d}.txt").read_text(encoding="utf-8")
    title = text.splitlines()[0]
    toks = tokens(text)
    plain = [strip_accents(t) for t in toks]

    counts = {t: count_term(plain, p, rule) for t, (p, rule) in TERMINOS.items()}
    datos.append({"Documento": d, "Fuente": r["Fuente"], "Título": title, **counts})
    meta.append({"Documento": d, "Fuente": r["Fuente"], "Evento": r["Evento"], "Enfoque": r["Enfoque"],
                 "Fecha": report[d]["Fecha"], "URL": r["URL"]})
    carac.append({"Documento": d, "Palabras totales": len(toks), "Oraciones": len(sentences(text)),
                  "Palabras distintas": len(set(toks)), "Términos especializados": sum(counts.values())})


def write(name, rows):
    with open(base / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


write("datos_proyecto.csv", datos)
write("metadatos.csv", meta)
write("caracteristicas_texto.csv", carac)

zero = [row["Documento"] for row in datos if sum(row[t] for t in TERMINOS) == 0]
print("documents with an all-zero term vector:", zero or "none")
