# %% [markdown]
# # Bloque II: reducción a $\mathbb{R}^2$ y trayectorias

# %%
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt
from comun import cargar, etiquetas, guardar_fig, guardar_resultados, COLOR_LADO

df, meta, carac, terminos = cargar()
etq = etiquetas(meta)

# %% [markdown]
# ## Problema 1: frecuencia acumulada de los 12 términos

# %%
acum = df[terminos].sum().sort_values(ascending=False)
t1, t2 = acum.index[:2]
print(acum)
print("Términos seleccionados:", t1, t2)

# %% [markdown]
# ## Problemas 2–4: vectores en $\mathbb{R}^2$, promedio y distancias

# %%
V = df[[t1, t2]].to_numpy(dtype=float)
tabla = pd.DataFrame({"Documento": df["Documento"], t1: V[:, 0].astype(int), t2: V[:, 1].astype(int)})
V_prom = V.mean(axis=0)
V_prom_exacto = [sp.Rational(int(df[t].sum()), 30) for t in (t1, t2)]
dist = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=2)
dist_prom = np.linalg.norm(V - V_prom, axis=1)
print("Promedio:", V_prom_exacto, V_prom)
tabla.assign(**{"Distancia al promedio": dist_prom.round(4)})

# %% [markdown]
# ## Problema 5: par de vectores con distancia máxima y segmento que los une

# %%
dmax = dist.max()
pares = [(i, j) for i in range(30) for j in range(i + 1, 30) if np.isclose(dist[i, j], dmax)]
ia, ib = pares[0]
Da, Db = V[ia], V[ib]
v = Db - Da
print("Pares empatados en la distancia máxima:", [(df.Documento[i], df.Documento[j]) for i, j in pares])
print(f"Da = {df.Documento[ia]} = {Da}, Db = {df.Documento[ib]} = {Db}, v = {v}, |v| = {dmax:.4f}")

# %%
plt.figure(figsize=(8, 7))
plt.imshow(dist, cmap="magma")
plt.colorbar(label="Distancia euclidiana", fraction=0.046, pad=0.04)
plt.xticks(range(30), etq, rotation=90, fontsize=7); plt.yticks(range(30), etq, fontsize=7)
plt.title(f"Distancias entre los vectores en $\\mathbb{{R}}^2$ ({t1}, {t2})")
guardar_fig("b2_mapa_distancias"); plt.show()

orden = np.argsort(dist_prom)
plt.figure(figsize=(11, 4))
plt.bar(range(30), dist_prom[orden], color=[COLOR_LADO[meta.Enfoque[i]] for i in orden])
plt.xticks(range(30), [etq[i] for i in orden], rotation=90, fontsize=7)
plt.ylabel("Distancia"); plt.title("Distancia de cada vector al promedio (orden creciente)")
guardar_fig("b2_barras_promedio"); plt.show()

# %% [markdown]
# ## Problemas 8–10: radio promedio, círculo y elipse

# %%
r = dist_prom.mean()
a = np.abs(V[:, 0] - V_prom[0]).max()
b = np.abs(V[:, 1] - V_prom[1]).max()
a_ex = max(abs(sp.Rational(int(x)) - V_prom_exacto[0]) for x in V[:, 0])
b_ex = max(abs(sp.Rational(int(y)) - V_prom_exacto[1]) for y in V[:, 1])
print(f"r = {r:.4f}, a = {a_ex} = {a:.4f}, b = {b_ex} = {b:.4f}")

# %% [markdown]
# ## Problemas 12–17: derivadas, ortogonalidad con $\vec v$ y rectas tangentes
# Círculo: $\gamma_C'(t)\cdot\vec v = -r v_1\sin t + r v_2\cos t = 0 \iff \tan t = v_2/v_1$.
# Elipse: $\gamma_E'(t)\cdot\vec v = -a v_1\sin t + b v_2\cos t = 0 \iff \tan t = \dfrac{b v_2}{a v_1}$.

# %%
tC = np.arctan2(v[1], v[0]) % np.pi
tE = np.arctan2(b * v[1], a * v[0]) % np.pi
tC_pts, tE_pts = [tC, tC + np.pi], [tE, tE + np.pi]
gC = lambda t: np.array([V_prom[0] + r * np.cos(t), V_prom[1] + r * np.sin(t)])
dgC = lambda t: np.array([-r * np.sin(t), r * np.cos(t)])
gE = lambda t: np.array([V_prom[0] + a * np.cos(t), V_prom[1] + b * np.sin(t)])
dgE = lambda t: np.array([-a * np.sin(t), b * np.cos(t)])
for t in tC_pts:
    assert abs(dgC(t) @ v) < 1e-9
for t in tE_pts:
    assert abs(dgE(t) @ v) < 1e-9
print("Círculo: t =", np.round(tC_pts, 6), "puntos", [gC(t).round(4) for t in tC_pts])
print("Elipse:  t =", np.round(tE_pts, 6), "puntos", [gE(t).round(4) for t in tE_pts])

# %%
t = np.linspace(0, 2 * np.pi, 400)
s = np.linspace(-1.2, 1.2, 50)


def base_plot(tangentes):
    plt.figure(figsize=(9, 7))
    for lado, col in COLOR_LADO.items():
        msk = meta.Enfoque == lado
        jit = (np.random.default_rng(0).normal(0, 0.07, (msk.sum(), 2)))  # separa puntos repetidos
        plt.scatter(V[msk, 0] + jit[:, 0], V[msk, 1] + jit[:, 1], color=col, s=28, label=f"Notas sobre {lado}", zorder=3)
    plt.scatter(*V_prom, marker="*", s=250, color="gold", edgecolor="k", label=r"Promedio $\bar D$", zorder=4)
    tt = np.linspace(0, 1, 2)
    plt.plot(Da[0] + tt * v[0], Da[1] + tt * v[1], "k--", label=r"Recta $\gamma_R$")
    plt.plot(*gC(t), color="#2a9d8f", label=r"Círculo $\gamma_C$")
    plt.plot(*gE(t), color="#e76f51", label=r"Elipse $\gamma_E$")
    if tangentes:
        for g, dg, t0, col, nombre in [(gC, dgC, tC, "#2a9d8f", "C"), (gE, dgE, tE, "#e76f51", "E")]:
            L = g(t0)[:, None] + s[None, :] * dg(t0)[:, None]
            plt.plot(*L, ":", color=col, lw=2, label=f"Recta tangente $L_{nombre}$")
            plt.scatter(*g(t0), color=col, edgecolor="k", s=60, zorder=5)
    plt.xlabel(f"Frecuencia de «{t1}»"); plt.ylabel(f"Frecuencia de «{t2}»")
    plt.axis("equal"); plt.grid(alpha=0.3); plt.legend(fontsize=8, loc="upper right")


base_plot(False); plt.title("Vectores, promedio y trayectorias recta, circular y elíptica")
guardar_fig("b2_trayectorias"); plt.show()
base_plot(True); plt.title("Trayectorias y rectas tangentes en los puntos donde $\\gamma'(t)\\perp\\vec v$")
guardar_fig("b2_tangentes"); plt.show()

# %%
guardar_resultados("bloque2", {
    "acumulada": acum.to_dict(), "t1": t1, "t2": t2,
    "V": V, "V_prom": V_prom, "V_prom_tex": [sp.latex(q) for q in V_prom_exacto],
    "dist_prom": dist_prom, "pares_max": [[df.Documento[i], df.Documento[j]] for i, j in pares],
    "Da_doc": df.Documento[ia], "Db_doc": df.Documento[ib], "Da": Da, "Db": Db, "v": v, "dmax": dmax,
    "r": r, "a": a, "b": b, "a_tex": sp.latex(a_ex), "b_tex": sp.latex(b_ex),
    "tC": tC_pts, "tE": tE_pts, "pC": [gC(x) for x in tC_pts], "pE": [gE(x) for x in tE_pts],
    "dgC0": dgC(tC), "dgE0": dgE(tE),
})
