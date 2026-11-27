# %% [markdown]
# # Bloque I: representación vectorial de los documentos
# Cada nota $D_i$ se representa como un vector en $\mathbb{R}^{12}$ con las frecuencias de los 12 términos de encuadre.
# Los datos vienen de `data/datos_proyecto.csv`, construido a partir de las 30 notas reales (ver `data/README.md`).

# %%
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from comun import cargar, etiquetas, guardar_fig, guardar_resultados, COLOR_LADO

df, meta, carac, terminos = cargar()
etq = etiquetas(meta)
X = df[terminos].to_numpy(dtype=float)
df[["Documento", "Fuente"] + terminos]

# %% [markdown]
# ## Problemas 4–5: vectorización y distancias euclidianas
# $d(D_i, D_j) = \lVert D_i - D_j \rVert = \sqrt{\sum_k (x_{i,k} - x_{j,k})^2}$

# %%
dist = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
pd.DataFrame(dist, index=df["Documento"], columns=df["Documento"]).round(3)


# %%
def heatmap(M, titulo, etiqueta_barra, nombre, cmap="magma"):
    plt.figure(figsize=(9.5, 8))
    plt.imshow(M, cmap=cmap, interpolation="nearest")
    plt.colorbar(label=etiqueta_barra, fraction=0.046, pad=0.04)
    plt.xticks(range(30), etq, rotation=90, fontsize=7)
    plt.yticks(range(30), etq, fontsize=7)
    for k in range(6, 30, 6):  # separa los medios
        plt.axhline(k - 0.5, color="white", lw=0.8)
        plt.axvline(k - 0.5, color="white", lw=0.8)
    plt.title(titulo)
    guardar_fig(nombre)
    plt.show()


heatmap(dist, "Distancias euclidianas entre los 30 documentos", "Distancia euclidiana", "b1_mapa_distancias")

# %% [markdown]
# ## Problemas 7–9: vector promedio y distancia de cada documento al promedio

# %%
D_prom = X.mean(axis=0)
dist_prom = np.linalg.norm(X - D_prom, axis=1)
print("Vector promedio:", dict(zip(terminos, D_prom.round(4))))
pd.DataFrame({"Documento": df["Documento"], "Distancia al promedio": dist_prom}).round(4)


# %%
def barras(valores, titulo, ylabel, nombre):
    orden = np.argsort(valores)
    colores = [COLOR_LADO[meta["Enfoque"][i]] for i in orden]
    plt.figure(figsize=(11, 4.2))
    plt.bar(range(30), valores[orden], color=colores)
    plt.xticks(range(30), [etq[i] for i in orden], rotation=90, fontsize=7)
    plt.ylabel(ylabel)
    plt.title(titulo)
    from matplotlib.patches import Patch
    plt.legend(handles=[Patch(color=c, label=f"Nota sobre {l}") for l, c in COLOR_LADO.items()], fontsize=8)
    guardar_fig(nombre)
    plt.show()


barras(dist_prom, "Distancia de cada documento al vector promedio (orden creciente)", "Distancia", "b1_barras_promedio")

# %% [markdown]
# ## Problemas 10–15: normalización $\hat D_i = D_i/\lVert D_i\rVert$
# La normalización elimina el efecto de la longitud de la nota: solo queda la *proporción* entre los términos,
# es decir, el perfil de encuadre.

# %%
normas = np.linalg.norm(X, axis=1)
N = X / normas[:, None]
dist_n = np.linalg.norm(N[:, None, :] - N[None, :, :], axis=2)
pd.DataFrame(N, index=df["Documento"], columns=terminos).round(4)

# %%
heatmap(dist_n, "Distancias entre los vectores normalizados", "Distancia euclidiana", "b1_mapa_normalizados")

# %%
N_prom = N.mean(axis=0)
dist_nprom = np.linalg.norm(N - N_prom, axis=1)
barras(dist_nprom, r"Distancia de cada vector normalizado al promedio $\hat{D}$ (orden creciente)", "Distancia",
       "b1_barras_normalizados")

# %% [markdown]
# ## Problemas 16–17: ángulos entre vectores normalizados
# $\theta_{ij} = \arccos(\hat D_i \cdot \hat D_j)$, ya que $\lVert \hat D_i\rVert = 1$.

# %%
ang = np.degrees(np.arccos(np.clip(N @ N.T, -1.0, 1.0)))
heatmap(ang, "Ángulos entre los vectores normalizados (grados)", "Ángulo (°)", "b1_mapa_angulos", cmap="viridis")

# %% [markdown]
# ## Problemas 18–20: proyección ortogonal sobre $\hat D$
# $\operatorname{proy}_{\hat D}\hat D_i = \dfrac{\hat D_i\cdot \hat D}{\lVert \hat D\rVert^2}\,\hat D = c_i\,\hat D$.
# Todas las proyecciones están sobre la misma recta, así que $\lVert c_i\hat D - c_j \hat D\rVert = |c_i - c_j|\,\lVert \hat D\rVert$.

# %%
c_proy = (N @ N_prom) / (N_prom @ N_prom)
P = c_proy[:, None] * N_prom
dist_p = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
assert np.allclose(dist_p, np.abs(c_proy[:, None] - c_proy[None, :]) * np.linalg.norm(N_prom))
heatmap(dist_p, "Distancias entre las proyecciones sobre el vector promedio", "Distancia", "b1_mapa_proyecciones")

# %% [markdown]
# ## Análisis del sesgo: ¿se describe distinto a Morena y a la oposición?
# Se compara, para cada medio, el ángulo entre el promedio de sus notas sobre Morena y el promedio de sus notas sobre la oposición.

# %%
lado = meta["Enfoque"].to_numpy()
fuente = meta["Fuente"].to_numpy()
iu = np.triu_indices(30, 1)
mismo_lado = lado[iu[0]] == lado[iu[1]]
mismo_medio = fuente[iu[0]] == fuente[iu[1]]


def angulo(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))


por_medio = {}
for s in pd.unique(fuente):
    m = N[(fuente == s) & (lado == "Morena")].mean(axis=0)
    o = N[(fuente == s) & (lado == "Oposición")].mean(axis=0)
    por_medio[s] = angulo(m, o)
por_medio = pd.Series(por_medio).sort_values()

plt.figure(figsize=(7, 3.4))
plt.barh(por_medio.index, por_medio.values, color=["#777"] * 4 + ["#8c1d40"])
for i, v in enumerate(por_medio.values):
    plt.text(v + 1, i, f"{v:.1f}°", va="center", fontsize=9)
plt.xlabel("Ángulo entre el perfil promedio Morena y el perfil promedio oposición (°)")
plt.xlim(0, 90)
plt.title("Separación de vocabulario por medio")
guardar_fig("b1_sesgo_por_medio")
plt.show()

participacion = (df[terminos].groupby(meta["Enfoque"]).sum().loc["Morena"] / df[terminos].sum())
print(por_medio.round(1)); print(participacion.round(2))

# %%
guardar_resultados("bloque1", {
    "terminos": terminos,
    "D_prom": D_prom, "dist_prom": dist_prom, "N_prom": N_prom, "dist_nprom": dist_nprom,
    "normas": normas, "c_proy": c_proy, "norma_N_prom": np.linalg.norm(N_prom),
    "dist_max": dist.max(), "par_dist_max": [int(i) for i in np.unravel_index(dist.argmax(), dist.shape)],
    "ang_mismo_lado": ang[iu][mismo_lado].mean(), "ang_distinto_lado": ang[iu][~mismo_lado].mean(),
    "ang_mismo_medio": ang[iu][mismo_medio].mean(), "ang_distinto_medio": ang[iu][~mismo_medio].mean(),
    "ang_por_medio": por_medio.to_dict(),
    "participacion_morena": participacion.to_dict(),
    "totales": df[terminos].sum().to_dict(),
    "min_dist_prom": [df["Documento"][dist_prom.argmin()], dist_prom.min()],
    "max_dist_prom": [df["Documento"][dist_prom.argmax()], dist_prom.max()],
    "min_dist_nprom": [df["Documento"][dist_nprom.argmin()], dist_nprom.min()],
    "max_dist_nprom": [df["Documento"][dist_nprom.argmax()], dist_nprom.max()],
    "ang_min": ang[iu].min(), "ang_max": ang[iu].max(), "n_ortogonales": int((np.isclose(ang[iu], 90)).sum()),
})
