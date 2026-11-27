# %% [markdown]
# # Bloque III: características en $\mathbb{R}^3$ y superficie cuadrática
# A diferencia del ejemplo del curso, aquí las palabras, oraciones y palabras distintas **se contaron en los textos reales**
# (`data/caracteristicas_texto.csv`), no se simularon.

# %%
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt
from comun import (cargar, caracteristicas, ajustar_modelo, f_modelo, guardar_fig, guardar_resultados,
                   COLOR_LADO)

df, meta, carac, terminos = cargar()
x, y, z = caracteristicas()
tabla = carac.assign(x=x, y=y, z=z)
tabla.round(4)

# %% [markdown]
# ## Problema 2: nube de puntos en $\mathbb{R}^3$

# %%
fig = plt.figure(figsize=(8, 6.5)); ax = fig.add_subplot(111, projection="3d")
for lado, col in COLOR_LADO.items():
    m = (meta.Enfoque == lado).to_numpy()
    ax.scatter(x[m], y[m], z[m], color=col, s=30, label=f"Notas sobre {lado}")
for i, d in enumerate(df.Documento):
    ax.text(x[i], y[i], z[i], d, fontsize=6)
ax.set_xlabel("x: palabras por oración"); ax.set_ylabel("y: frecuencia relativa de términos"); ax.set_zlabel("z: diversidad léxica")
ax.legend(fontsize=8); ax.set_title("Los 30 documentos como puntos $P_i=(x_i,y_i,z_i)$")
guardar_fig("b3_nube"); plt.show()

# %% [markdown]
# ## Problemas 3–4: mínimos cuadrados $A^TA\beta = A^Tz$, valores estimados y error

# %%
beta = ajustar_modelo()
a, b, c, d, e, g = beta
zhat = f_modelo(beta, x, y)
err = z - zhat
E = float((err**2).sum())
A = np.column_stack([np.ones_like(x), x, y, x**2, x * y, y**2])
print("Coeficientes:", dict(zip("abcdeg", beta)))
print("E =", E, " R² =", 1 - E / ((z - z.mean())**2).sum(), " cond(AᵀA) =", np.linalg.cond(A.T @ A))
pd.DataFrame({"Documento": df.Documento, "z": z, "ẑ": zhat, "e": err}).round(4)

# %%
plt.figure(figsize=(10, 3.6))
plt.bar(df.Documento, err, color=[COLOR_LADO[s] for s in meta.Enfoque])
plt.axhline(0, color="k", lw=0.8); plt.xticks(rotation=90, fontsize=8)
plt.ylabel("$e_i = z_i - \\hat z_i$"); plt.title("Errores del ajuste por mínimos cuadrados")
guardar_fig("b3_errores"); plt.show()

# %% [markdown]
# ## Problemas 5–7: dominio de interés y superficie

# %%
xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
gx, gy = np.meshgrid(np.linspace(xmin, xmax, 80), np.linspace(ymin, ymax, 80))
gz = f_modelo(beta, gx, gy)


def superficie(con_puntos, nombre, titulo):
    fig = plt.figure(figsize=(8, 6.5)); ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(gx, gy, gz, cmap="viridis", alpha=0.75 if con_puntos else 0.95, linewidth=0)
    if con_puntos:
        for lado, col in COLOR_LADO.items():
            m = (meta.Enfoque == lado).to_numpy()
            ax.scatter(x[m], y[m], z[m], color=col, s=25, depthshade=False, label=f"Notas sobre {lado}")
        ax.legend(fontsize=8)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(titulo); guardar_fig(nombre); plt.show()


superficie(False, "b3_superficie", "Superficie ajustada $z=f(x,y)$ sobre $R$")
superficie(True, "b3_superficie_puntos", "Datos $P_i$ y superficie ajustada")

# %% [markdown]
# ## Problemas 8–9: trazas
# Fijando $x=x^*$: $z = (a + bx^* + dx^{*2}) + (c + ex^*)\,y + g\,y^2$.
# Fijando $y=y^*$: $z = (a + cy^* + gy^{*2}) + (b + ey^*)\,x + d\,x^2$.

# %%
xs = [xmin + p * (xmax - xmin) for p in (0.25, 0.5, 0.75)]
ys = [ymin + p * (ymax - ymin) for p in (0.25, 0.5, 0.75)]
trazas_x = [(a + b * xv + d * xv**2, c + e * xv, g) for xv in xs]   # coeficientes en y: const, lineal, cuadrático
trazas_y = [(a + c * yv + g * yv**2, b + e * yv, d) for yv in ys]   # coeficientes en x
tt_y = np.linspace(ymin, ymax, 200); tt_x = np.linspace(xmin, xmax, 200)

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for xv, col in zip(xs, ["#264653", "#2a9d8f", "#e9c46a"]):
    axs[0].plot(tt_y, f_modelo(beta, xv, tt_y), color=col, label=f"$x={xv:.3f}$")
for yv, col in zip(ys, ["#264653", "#2a9d8f", "#e9c46a"]):
    axs[1].plot(tt_x, f_modelo(beta, tt_x, yv), color=col, label=f"$y={yv:.5f}$")
axs[0].set_xlabel("y"); axs[0].set_ylabel("z"); axs[0].set_title("Trazas $z=f(x_j^*,y)$ en el plano $(y,z)$")
axs[1].set_xlabel("x"); axs[1].set_ylabel("z"); axs[1].set_title("Trazas $z=f(x,y_j^*)$ en el plano $(x,z)$")
for ax_ in axs:
    ax_.legend(fontsize=8); ax_.grid(alpha=0.3)
guardar_fig("b3_trazas"); plt.show()

fig = plt.figure(figsize=(12, 5))
for k, (vals, eje) in enumerate([(xs, "x"), (ys, "y")]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.plot_surface(gx, gy, gz, cmap="viridis", alpha=0.45, linewidth=0)
    for v, col in zip(vals, ["#264653", "#2a9d8f", "#e76f51"]):
        if eje == "x":
            ax.plot(np.full_like(tt_y, v), tt_y, f_modelo(beta, v, tt_y), color=col, lw=3)
        else:
            ax.plot(tt_x, np.full_like(tt_x, v), f_modelo(beta, tt_x, v), color=col, lw=3)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(f"Trazas con {eje} fijo sobre la superficie")
guardar_fig("b3_trazas_3d"); plt.show()

# %% [markdown]
# ## Problema 10: extremos de $f$ sobre $R$
# $f$ es continua y $R$ es compacto, así que los extremos existen. Se buscan entre: el punto crítico interior, los
# puntos críticos de $f$ restringida a cada lado (parábolas en una variable) y las cuatro esquinas.

# %%
X, Y = sp.symbols("x y")
fs = sum(sp.Float(k, 15) * t for k, t in zip(beta, [1, X, Y, X**2, X * Y, Y**2]))
crit = sp.solve([sp.diff(fs, X), sp.diff(fs, Y)], [X, Y], dict=True)[0]
cand = []
xc, yc = float(crit[X]), float(crit[Y])
if xmin <= xc <= xmax and ymin <= yc <= ymax:
    cand.append(("interior", xc, yc))
for nombre, fijo, var, lo, hi in [("y=ymin", (Y, ymin), X, xmin, xmax), ("y=ymax", (Y, ymax), X, xmin, xmax),
                                   ("x=xmin", (X, xmin), Y, ymin, ymax), ("x=xmax", (X, xmax), Y, ymin, ymax)]:
    h = fs.subs(*fijo)
    for s0 in sp.solve(sp.diff(h, var), var):
        s0 = float(s0)
        dentro = lo <= s0 <= hi
        print(f"lado {nombre}: crítico en {var} = {s0:.6f}  ({'dentro' if dentro else 'fuera'} del intervalo)")
        if dentro:
            cand.append((nombre, s0, fijo[1]) if var == X else (nombre, fijo[1], s0))
for px in (xmin, xmax):
    for py in (ymin, ymax):
        cand.append(("esquina", px, py))
cand = [(n, px, py, float(f_modelo(beta, px, py))) for n, px, py in cand]
tabla_cand = pd.DataFrame(cand, columns=["candidato", "x", "y", "f"])
zmin_row = tabla_cand.loc[tabla_cand.f.idxmin()]; zmax_row = tabla_cand.loc[tabla_cand.f.idxmax()]
tabla_cand

# %% [markdown]
# ## Problema 11: curvas de nivel $f(x,y)=c_j$

# %%
zmin, zmax = zmin_row.f, zmax_row.f
cs = [zmin + p * (zmax - zmin) for p in (0.25, 0.5, 0.75)]
fig = plt.figure(figsize=(12, 5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot_surface(gx, gy, gz, cmap="viridis", alpha=0.6, linewidth=0)
for cv, col in zip(cs, ["#264653", "#e9c46a", "#e76f51"]):
    ax.contour(gx, gy, gz, levels=[cv], colors=[col], offset=None, linewidths=2.5)
    ax.plot_surface(gx, gy, np.full_like(gz, cv), color=col, alpha=0.12)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("Planos $z=c_j$ cortando la superficie")
ax2 = fig.add_subplot(1, 2, 2)
cf = ax2.contour(gx, gy, gz, levels=cs, colors=["#264653", "#e9c46a", "#e76f51"], linewidths=2)
ax2.clabel(cf, fmt="%.4f", fontsize=8)
ax2.scatter(x, y, c=[COLOR_LADO[s] for s in meta.Enfoque], s=18)
ax2.plot(xc, yc, "k*", ms=12, label="punto crítico")
ax2.set_xlabel("x"); ax2.set_ylabel("y"); ax2.set_title("Curvas de nivel en el plano $(x,y)$"); ax2.legend(fontsize=8)
guardar_fig("b3_curvas_nivel"); plt.show()

# %%
guardar_resultados("bloque3", {
    "x": x, "y": y, "z": z, "zhat": zhat, "err": err, "E": E,
    "R2": 1 - E / ((z - z.mean())**2).sum(), "beta": beta,
    "palabras": carac["Palabras totales"].tolist(), "oraciones": carac["Oraciones"].tolist(),
    "distintas": carac["Palabras distintas"].tolist(), "terminos_esp": carac["Términos especializados"].tolist(),
    "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
    "xs": xs, "ys": ys, "trazas_x": trazas_x, "trazas_y": trazas_y,
    "critico": [xc, yc, float(f_modelo(beta, xc, yc))],
    "candidatos": tabla_cand.to_dict(orient="records"),
    "zmin": [zmin_row.candidato, zmin_row.x, zmin_row.y, zmin], "zmax": [zmax_row.candidato, zmax_row.x, zmax_row.y, zmax],
    "cs": cs,
})
