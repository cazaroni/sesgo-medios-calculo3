"""Shared tokenisation and term-family definitions.

A "term" is a family of word forms matched by a regex on accent-stripped,
lower-cased tokens, e.g. corrupción / corrupto / corruptos -> "corrupción".
"""
import re
import unicodedata

TOKEN = re.compile(r"[a-záéíóúüñ0-9]+", re.I)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def tokens(text: str) -> list[str]:
    """Lower-cased word tokens (accents kept). Pure numbers are not words."""
    return [t for t in TOKEN.findall(text.lower()) if not t.isdigit()]


# Candidate framing families (regex over accent-stripped tokens, full match).
CANDIDATES = {
    "corrupción": r"corrup\w*",
    "fraude": r"fraude\w*|fraudulent\w*",
    "violencia": r"violen\w*",
    "inseguridad": r"insegur\w*",
    "crimen": r"crimen|criminal\w*|delincuen\w*",
    "crítica": r"critic\w*",
    "acusación": r"acus\w*",
    "irregularidad": r"irregular\w*",
    "democracia": r"democra\w*",
    "autoritarismo": r"autoritari\w*",
    "pueblo": r"pueblo\w*",
    "transformación": r"transformacion\w*|4t",
    "triunfo": r"triunf\w*|victori\w*",
    "derrota": r"derrot\w*",
    "unidad": r"unidad\w*",
    "historia": r"histori\w*",
    "legado": r"legado\w*",
    "esperanza": r"esperanz\w*",
    "miedo": r"miedo\w*",
    "mentira": r"menti\w*|calumni\w*",
    "prian": r"prian\w*",
    "oposición": r"oposicion\w*|opositor\w*",
    "ciudadanos": r"ciudadan\w*",
    "mujeres": r"mujer\w*",
    "paz": r"paz",
    "bienestar": r"bienestar",
    "programas sociales": r"programas?",
    "elección": r"eleccion\w*|electoral\w*",
}


def count_family(toks_plain: list[str], pattern: str) -> int:
    rx = re.compile(pattern)
    return sum(1 for t in toks_plain if rx.fullmatch(t))
