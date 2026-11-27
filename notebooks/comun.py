"""Funciones compartidas por los notebooks de los Bloques I–VIII.

Carga los datos del proyecto, construye las características (x, y, z) y ajusta el
modelo cuadrático f(x, y) = a + bx + cy + dx² + exy + gy² por mínimos cuadrados.
Cada notebook guarda sus figuras en ../figuras y sus resultados en ../resultados.
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data"
FIGURAS = RAIZ / "figuras"
RESULTADOS = RAIZ / "resultados"
FIGURAS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)

matplotlib.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11,
})

COLOR_LADO = {"Morena": "#8c1d40", "Oposición": "#1f5fa8"}


def cargar():
    """Tabla de frecuencias (Bloque I), metadatos y conteos de texto (Bloque III)."""
    df = pd.read_csv(DATOS / "datos_proyecto.csv")
    meta = pd.read_csv(DATOS / "metadatos.csv")
    carac = pd.read_csv(DATOS / "caracteristicas_texto.csv")
    terminos = df.columns[3:].tolist()
    return df, meta, carac, terminos


def etiquetas(meta):
    """Etiqueta corta para los ejes: D1·EU·M, D2·EU·O, ..."""
    abrev = {"El Universal": "EU", "Milenio": "MI", "El Financiero": "EF",
             "Excélsior": "EX", "Regeneración": "RE"}
    return [f"{d}·{abrev[f]}·{e[0]}" for d, f, e in zip(meta["Documento"], meta["Fuente"], meta["Enfoque"])]


def caracteristicas():
    """Puntos P_i = (x_i, y_i, z_i) del Bloque III."""
    _, _, c, _ = cargar()
    x = c["Palabras totales"] / c["Oraciones"]
    y = c["Términos especializados"] / c["Palabras totales"]
    z = c["Palabras distintas"] / c["Palabras totales"]
    return x.to_numpy(float), y.to_numpy(float), z.to_numpy(float)


def ajustar_modelo():
    """Coeficientes (a, b, c, d, e, g) por mínimos cuadrados: AᵀA β = Aᵀz."""
    x, y, z = caracteristicas()
    A = np.column_stack([np.ones_like(x), x, y, x**2, x * y, y**2])
    beta = np.linalg.solve(A.T @ A, A.T @ z)
    return beta


def f_modelo(beta, x, y):
    a, b, c, d, e, g = beta
    return a + b * x + c * y + d * x**2 + e * x * y + g * y**2


def guardar_fig(nombre):
    plt.savefig(FIGURAS / f"{nombre}.png")


def guardar_resultados(bloque, datos):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RESULTADOS / f"{bloque}.json").write_text(json.dumps(datos, indent=2, ensure_ascii=False, default=conv), encoding="utf-8")


def leer_resultados(bloque):
    return json.loads((RESULTADOS / f"{bloque}.json").read_text(encoding="utf-8"))
