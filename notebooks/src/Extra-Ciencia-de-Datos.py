# %% [markdown]
# # Extensión opcional: ¿se puede *predecir* el sesgo?
# No existe una etiqueta de "nota sesgada", así que no se puede entrenar un modelo para predecir el sesgo de forma directa.
# Lo que sí se puede probar con rigor es lo siguiente:
# 1. **Clasificación:** ¿el vocabulario de encuadre basta para predecir de qué lado trata una nota? Se evalúa con validación
#    *leave-one-out* y entrenando con 4 medios para predecir el quinto.
# 2. **Palabras delatoras:** log-odds ponderados con prior de Dirichlet ("Fightin' Words", Monroe, Colaresi y Quinn, 2008).
# 3. **Pruebas de permutación exactas:** ¿la separación entre lados de cada medio (Bloque 1) es real o se explica por azar?

# %%
import sys
sys.path.insert(0, ".")
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from comun import cargar, guardar_fig, guardar_resultados, COLOR_LADO

df, meta, carac, terminos = cargar()
X = df[terminos].to_numpy(float)
N = X / np.linalg.norm(X, axis=1, keepdims=True)
y = (meta.Enfoque == "Morena").to_numpy(int)
fuente = meta.Fuente.to_numpy()
evento = meta.Evento.to_numpy()
medios = list(pd.unique(fuente))

# %% [markdown]
# ## 1. Clasificación del enfoque a partir del vocabulario
# Se prueban dos clasificadores sobre los vectores normalizados $\hat D_i$:
# - **Centroide más cercano por ángulo:** una nota se asigna al lado cuyo vector promedio forma el menor ángulo con ella.
#   Usa directamente las herramientas del Bloque 1.
# - **Regresión logística** con regularización L2.


# %%
def centroide(Ntr, ytr, Nte):
    cm, co = Ntr[ytr == 1].mean(0), Ntr[ytr == 0].mean(0)
    cos = lambda c: (Nte @ c) / np.linalg.norm(c)
    return (cos(cm) > cos(co)).astype(int), cos(cm) - cos(co)


def logistica(Ntr, ytr, Nte):
    m = LogisticRegression(C=1.0, max_iter=1000).fit(Ntr, ytr)
    return m.predict(Nte), m.predict_proba(Nte)[:, 1]


def evaluar(clf, grupos):
    """Predicción fuera de muestra: entrena sin el grupo y predice el grupo."""
    pred, score = np.zeros(30, int), np.zeros(30)
    for g in np.unique(grupos):
        te = grupos == g
        pred[te], score[te] = clf(N[~te], y[~te], N[te])
    return pred, score


res = {}
for nombre, clf in [("centroide", centroide), ("logistica", logistica)]:
    for esquema, grupos in [("LOO", np.arange(30)), ("medio_fuera", fuente)]:
        pred, score = evaluar(clf, grupos)
        acc = (pred == y).mean()
        p = stats.binomtest(int((pred == y).sum()), 30, 0.5, alternative="greater").pvalue
        res[(nombre, esquema)] = {"acc": acc, "p_binom": p, "pred": pred, "score": score}
        print(f"{nombre:10} {esquema:12} exactitud = {acc:.3f}  (p binomial vs. 50% = {p:.4f})")

# %% [markdown]
# El esquema **medio fuera** es el más exigente: el modelo nunca vio notas del medio que predice. Si aun así acierta,
# el vocabulario que distingue a los lados es común a toda la prensa y no un rasgo de un solo periódico.

# %%
pred, prob = res[("logistica", "medio_fuera")]["pred"], res[("logistica", "medio_fuera")]["score"]
acc_medio = {m: (pred[fuente == m] == y[fuente == m]).mean() for m in medios}
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, m in enumerate(medios):
    for lado, col in COLOR_LADO.items():
        sel = (fuente == m) & (meta.Enfoque.to_numpy() == lado)
        ax.scatter(prob[sel], np.full(sel.sum(), k) + (0.12 if lado == "Morena" else -0.12), color=col, s=45,
                   label=f"Nota sobre {lado}" if k == 0 else None, edgecolor="k", lw=0.4)
ax.axvline(0.5, color="gray", ls="--")
ax.set_yticks(range(len(medios)), [f"{m}  ({acc_medio[m]:.0%})" for m in medios])
ax.set_xlabel("P(la nota trata de Morena), predicha con un modelo entrenado sin ese medio")
ax.set_xlim(0, 1); ax.legend(fontsize=8, loc="lower right")
ax.set_title("Regresión logística, validación «medio fuera» (exactitud por medio entre paréntesis)")
guardar_fig("ex_prob_por_medio"); plt.show()

# %% [markdown]
# ## 2. Palabras que delatan el lado: log-odds ponderados con prior de Dirichlet
# Para cada término $w$:
# $$\delta_w=\log\frac{y^M_w+\alpha_w}{n^M+\alpha_0-y^M_w-\alpha_w}-\log\frac{y^O_w+\alpha_w}{n^O+\alpha_0-y^O_w-\alpha_w},\qquad
# \sigma^2(\delta_w)\approx\frac{1}{y^M_w+\alpha_w}+\frac{1}{y^O_w+\alpha_w},$$
# donde $y^M_w$ y $y^O_w$ son los conteos del término en las notas sobre Morena y sobre la oposición, y el prior es
# $\alpha_w=\alpha_0\,\frac{y_w}{n}$ con $\alpha_0=12$. Se reporta $z_w=\delta_w/\sigma(\delta_w)$.

# %%
yM = X[y == 1].sum(0); yO = X[y == 0].sum(0)
nM, nO = yM.sum(), yO.sum()
a0 = 12.0
aw = a0 * (yM + yO) / (nM + nO)
delta = np.log((yM + aw) / (nM + a0 - yM - aw)) - np.log((yO + aw) / (nO + a0 - yO - aw))
zw = delta / np.sqrt(1 / (yM + aw) + 1 / (yO + aw))
fw = pd.DataFrame({"término": terminos, "Morena": yM.astype(int), "Oposición": yO.astype(int), "z": zw}).sort_values("z")
plt.figure(figsize=(7, 4.5))
plt.barh(fw["término"], fw["z"], color=[COLOR_LADO["Morena"] if v > 0 else COLOR_LADO["Oposición"] for v in fw["z"]])
for v in (-1.96, 1.96):
    plt.axvline(v, color="gray", ls="--", lw=0.8)
plt.xlabel("z del log-odds  (positivo: asociado a notas sobre Morena)")
plt.title("Términos que distinguen la cobertura de cada lado")
guardar_fig("ex_fightin_words"); plt.show()
fw.round(3)

# %% [markdown]
# ## 3. Pruebas de permutación exactas para la separación por medio
# **Hipótesis nula:** dentro de cada medio y cada evento, la etiqueta Morena/oposición no influye en el vocabulario.
# Bajo esa hipótesis, intercambiar las dos etiquetas de un par (medio, evento) no cambia nada. Hay $2^{15}=32\,768$
# reetiquetados posibles, así que la distribución nula se enumera completa.
# - Estadístico global: el promedio, sobre los 5 medios, del ángulo entre los centroides de cada lado.
# - Estadístico «Regeneración vs. resto»: el ángulo de Regeneración menos el promedio de los otros cuatro.


# %%
def angulo(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))


eventos = sorted(pd.unique(evento))
ang_patrones = {}   # medio -> ángulo para cada uno de los 8 patrones de intercambio
for m in medios:
    vals = []
    for patron in itertools.product([0, 1], repeat=3):
        lab = y.copy()
        for flip, ev in zip(patron, eventos):
            if flip:
                sel = (fuente == m) & (evento == ev)
                lab[sel] = 1 - lab[sel]
        sel = fuente == m
        vals.append(angulo(N[sel & (lab == 1)].mean(0), N[sel & (lab == 0)].mean(0)))
    ang_patrones[m] = np.array(vals)
obs = {m: ang_patrones[m][0] for m in medios}

otros = [m for m in medios if m != "Regeneración"]
glob, rvr = [], []
for combo in itertools.product(range(8), repeat=len(medios)):
    a = {m: ang_patrones[m][c] for m, c in zip(medios, combo)}
    glob.append(np.mean(list(a.values())))
    rvr.append(a["Regeneración"] - np.mean([a[m] for m in otros]))
glob, rvr = np.array(glob), np.array(rvr)
obs_glob = np.mean(list(obs.values()))
obs_rvr = obs["Regeneración"] - np.mean([obs[m] for m in otros])
p_glob = (glob >= obs_glob - 1e-12).mean()
p_rvr = (rvr >= obs_rvr - 1e-12).mean()
p_medio = {m: (ang_patrones[m] >= obs[m] - 1e-12).mean() for m in medios}
print(f"global: observado {obs_glob:.2f}°, p = {p_glob:.4f}")
print(f"Regeneración − resto: observado {obs_rvr:.2f}°, p = {p_rvr:.4f}")
print({m: round(v, 3) for m, v in p_medio.items()})

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, dist, o, p, t in [(axs[0], glob, obs_glob, p_glob, "Ángulo promedio entre lados (5 medios)"),
                          (axs[1], rvr, obs_rvr, p_rvr, "Regeneración menos el promedio de los otros")]:
    ax.hist(dist, bins=60, color="#999")
    ax.axvline(o, color="#8c1d40", lw=2, label=f"observado = {o:.1f}°  (p = {p:.3f})")
    ax.set_xlabel("grados"); ax.set_title(t); ax.legend(fontsize=8)
axs[0].set_ylabel("reetiquetados")
guardar_fig("ex_permutaciones"); plt.show()

# %%
guardar_resultados("extra", {
    "acc": {f"{k[0]}_{k[1]}": v["acc"] for k, v in res.items()},
    "p_binom": {f"{k[0]}_{k[1]}": v["p_binom"] for k, v in res.items()},
    "acc_medio": acc_medio,
    "fightin": fw.set_index("término")["z"].to_dict(),
    "obs_angulos": obs, "p_medio": p_medio,
    "obs_glob": obs_glob, "p_glob": p_glob, "obs_rvr": obs_rvr, "p_rvr": p_rvr,
    "n_perm": len(glob),
})
