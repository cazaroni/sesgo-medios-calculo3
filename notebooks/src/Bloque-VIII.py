# %% [markdown]
# # Bloque VIII: integral doble del modelo y valor promedio
# Se trabaja con el modelo cuadrático ajustado en el Bloque III,
# $f(x,y)=a+bx+cy+dx^2+exy+gy^2$, donde $x$ es la longitud promedio de oración,
# $y$ la frecuencia relativa de los 12 términos de encuadre y $z$ la diversidad léxica.
# En este bloque se integra $f$ sobre una región rectangular $R$ y se compara el promedio continuo del modelo
# con el promedio empírico de los $z_i$.

# %%
import sys
sys.path.insert(0, ".")
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.integrate import dblquad
from comun import caracteristicas, ajustar_modelo, f_modelo, guardar_fig, guardar_resultados, cargar, COLOR_LADO

x, y, z = caracteristicas()
beta = ajustar_modelo()
a, b, c, d, e, g = beta
df, meta, carac, terminos = cargar()
lado = meta["Enfoque"].to_numpy()
print("Coeficientes (a, b, c, d, e, g):", beta)

# %% [markdown]
# ## Problema 1: región $R$
# El dominio de interés es el rectángulo delimitado por los valores mínimo y máximo de $x$ y de $y$ observados en los 30 documentos.
# Se elige $R=[15,30]\times[0.01,0.03]$ y se verifica que está contenida en él.

# %%
x1, x2 = 15, 30
y1, y2 = sp.Rational(1, 100), sp.Rational(3, 100)
x1f, x2f, y1f, y2f = 15.0, 30.0, 0.01, 0.03
dom_x = (x.min(), x.max())
dom_y = (y.min(), y.max())
dentro_x = dom_x[0] <= x1f and x2f <= dom_x[1]
dentro_y = dom_y[0] <= y1f and y2f <= dom_y[1]
print(f"Dominio de interés: [{dom_x[0]:.4f}, {dom_x[1]:.4f}] x [{dom_y[0]:.7f}, {dom_y[1]:.7f}]")
print(f"R = [{x1}, {x2}] x [{float(y1)}, {float(y2)}]  ->  x en dominio: {dentro_x},  y en dominio: {dentro_y}")

en_R = (x >= x1f) & (x <= x2f) & (y >= y1f) & (y <= y2f)
print("Documentos dentro de R:", int(en_R.sum()), "de 30:", [meta['Documento'][i] for i in np.where(en_R)[0]])
area = (x2 - x1) * (y2 - y1)
print("Área de R:", area, "=", float(area))

# %% [markdown]
# ## Problema 2: $\iint_R f\,dA$ con el orden $dy\,dx$
# Se toman los coeficientes numéricos del ajuste como racionales exactos (los decimales de doble precisión) y se integra con SymPy.
# Primero $\int_{0.01}^{0.03} f\,dy$, que es un polinomio en $x$, y luego su integral en $x$.

# %%
X, Y = sp.symbols("x y", real=True)
A_, B_, C_, D_, E_, G_ = [sp.Rational(float(v)) for v in beta]
f_sym = A_ + B_ * X + C_ * Y + D_ * X**2 + E_ * X * Y + G_ * Y**2
print("f(x,y) =", sp.N(f_sym, 8))

# Orden dy dx
P_x = sp.expand(sp.integrate(f_sym, (Y, y1, y2)))          # ∫ f dy  (polinomio en x)
I_dydx = sp.integrate(P_x, (X, x1, x2))
p2, p1, p0 = [float(v) for v in sp.Poly(P_x, X).all_coeffs()]
print(f"∫ f dy = {p2:.10e} x^2 + ({p1:.10e}) x + ({p0:.10e})")
print("∬ f dA (dy dx) =", sp.N(I_dydx, 12))

# %% [markdown]
# ## Problema 3: orden $dx\,dy$ y Teorema de Fubini
# Ahora se integra primero respecto de $x$ (un polinomio en $y$) y luego respecto de $y$.
# Como $f$ es polinomial, es continua sobre el rectángulo $R$ y el Teorema de Fubini garantiza que las dos integrales iteradas coinciden.

# %%
Q_y = sp.expand(sp.integrate(f_sym, (X, x1, x2)))          # ∫ f dx  (polinomio en y)
I_dxdy = sp.integrate(Q_y, (Y, y1, y2))
q2, q1, q0 = [float(v) for v in sp.Poly(Q_y, Y).all_coeffs()]
print(f"∫ f dx = {q2:.10e} y^2 + ({q1:.10e}) y + ({q0:.10e})")
print("∬ f dA (dx dy) =", sp.N(I_dxdy, 12))
print("¿Coinciden exactamente (racionales)?", sp.simplify(I_dydx - I_dxdy) == 0)

# Verificación numérica con scipy (dblquad integra func(y, x), con x exterior)
I_num, err_num = dblquad(lambda yy, xx: f_modelo(beta, xx, yy), x1f, x2f, y1f, y2f)
print("dblquad:", I_num, " (error estimado", err_num, ")")

# Aporte de cada término a la integral (útil para la solución analítica)
dx_, dy_ = x2f - x1f, y2f - y1f
s2x, s2y = (x2f**2 - x1f**2) / 2, (y2f**2 - y1f**2) / 2
s3x, s3y = (x2f**3 - x1f**3) / 3, (y2f**3 - y1f**3) / 3
aportes = {
    "a": a * dx_ * dy_, "bx": b * s2x * dy_, "cy": c * dx_ * s2y,
    "dx2": d * s3x * dy_, "exy": e * s2x * s2y, "gy2": g * dx_ * s3y,
}
print({k: round(float(v), 9) for k, v in aportes.items()}, "suma =", sum(aportes.values()))

# Integrales exteriores término a término (útil para mostrar la evaluación a mano)
ext_dydx = {"x2": p2 * s3x, "x1": p1 * s2x, "x0": p0 * dx_}
ext_dxdy = {"y2": q2 * s3y, "y1": q1 * s2y, "y0": q0 * dy_}
print("∫ P dx por términos:", {k: round(v, 9) for k, v in ext_dydx.items()}, "suma =", sum(ext_dydx.values()))
print("∫ Q dy por términos:", {k: round(v, 9) for k, v in ext_dxdy.items()}, "suma =", sum(ext_dxdy.values()))

# %% [markdown]
# ## Problema 4: valor promedio de $f$ sobre $R$
# $f_{\text{prom}}=\dfrac{1}{\text{Área}(R)}\iint_R f\,dA$.

# %%
I_val = float(I_dydx)
f_prom = I_val / float(area)
f_centro = float(f_modelo(beta, (x1f + x2f) / 2, (y1f + y2f) / 2))
gx, gy = np.meshgrid(np.linspace(x1f, x2f, 200), np.linspace(y1f, y2f, 200))
Fg = f_modelo(beta, gx, gy)
print(f"Área(R) = {float(area)}")
print(f"∬ f dA = {I_val:.9f}")
print(f"f_prom = {f_prom:.9f}")
print(f"f en el centro de R = {f_centro:.9f}  | min f en R ≈ {Fg.min():.6f}, max f en R ≈ {Fg.max():.6f}")

# %% [markdown]
# ## Problema 5: promedio empírico $\bar z$ y comparación
# El promedio empírico es una media aritmética sobre las observaciones. El promedio del modelo pesa por igual cada punto del *área* de $R$.
# Se calcula $\bar z$ con los 30 documentos (lo que pide el enunciado) y también con los documentos que caen dentro de $R$.

# %%
z_prom_30 = z.mean()
z_prom_R = z[en_R].mean()
ajust = f_modelo(beta, x, y)
print(f"z promedio (30 documentos)     = {z_prom_30:.9f}")
print(f"z promedio (documentos en R, n={en_R.sum()}) = {z_prom_R:.9f}")
print(f"f_prom (modelo, área de R)     = {f_prom:.9f}")
print(f"Diferencia f_prom - z̄(30)      = {f_prom - z_prom_30:+.6f}")
print(f"Diferencia f_prom - z̄(en R)    = {f_prom - z_prom_R:+.6f}")
# Con intercepto en el modelo de mínimos cuadrados, los residuos suman 0: la media de los valores ajustados es z̄
print(f"Media de f(x_i,y_i) con los 30 = {ajust.mean():.9f}  (igual a z̄ por mínimos cuadrados)")
print(f"Media de f(x_i,y_i) con los {en_R.sum()} de R = {ajust[en_R].mean():.9f}")
print(f"z̄ de los {(~en_R).sum()} documentos fuera de R = {z[~en_R].mean():.9f};  de ellos, {(y[~en_R] < y1f).sum()} tienen y < 0.01")
print(f"Documentos en R con y por debajo del centro de R (0.02): {(y[en_R] < (y1f + y2f) / 2).sum()} de {en_R.sum()}")
print(f"Centroide de los documentos en R: ({x[en_R].mean():.3f}, {y[en_R].mean():.5f})  | centro de R: ({(x1f+x2f)/2}, {(y1f+y2f)/2})")
print(f"Residuo medio en R (z - f): {np.mean(z[en_R] - ajust[en_R]):+.6f}")
# Descomposición de la diferencia z̄(R) - f_prom en dos efectos
efecto_muestreo = ajust[en_R].mean() - f_prom        # dónde están los documentos dentro de R (no uniforme)
efecto_residuo = z_prom_R - ajust[en_R].mean()       # lo observado (z_i) frente a lo ajustado f(x_i, y_i)
print(f"z̄(R) - f_prom = {z_prom_R - f_prom:+.6f} = efecto de muestreo {efecto_muestreo:+.6f} + efecto de residuos {efecto_residuo:+.6f}")

# %% [markdown]
# ### Figura 1: la región $R$ y los documentos
# Plano $(x,y)$ con el dominio de interés, la región $R$ y los 30 documentos. Muestra que los documentos no están repartidos de manera uniforme sobre $R$.

# %%
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.add_patch(plt.Rectangle((dom_x[0], dom_y[0]), dom_x[1] - dom_x[0], dom_y[1] - dom_y[0], fill=False, ls="--", ec="gray", lw=1.2,
                           label="Dominio de interés"))
ax.add_patch(plt.Rectangle((x1f, y1f), x2f - x1f, y2f - y1f, fc="#f2c94c", alpha=0.35, ec="#b8860b", lw=1.8, label="Región $R=[15,30]\\times[0.01,0.03]$"))
for l, col in COLOR_LADO.items():
    m = lado == l
    ax.scatter(x[m & en_R], y[m & en_R], c=col, s=46, edgecolor="k", lw=0.6, label=f"Nota sobre {l} (dentro de R)")
    ax.scatter(x[m & ~en_R], y[m & ~en_R], c=col, s=30, marker="x", lw=1.4, label=f"Nota sobre {l} (fuera de R)")
ax.scatter(x[en_R].mean(), y[en_R].mean(), c="k", marker="*", s=170, zorder=5, label="Centroide de los documentos en R")
ax.scatter((x1f + x2f) / 2, (y1f + y2f) / 2, c="k", marker="P", s=80, zorder=5, label="Centro de R")
ax.set_xlabel("x: longitud promedio de oración (palabras)")
ax.set_ylabel("y: frecuencia relativa de términos de encuadre")
ax.set_title("Región R y documentos en el plano (x, y)")
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, framealpha=0.95)
ax.set_xlim(dom_x[0] - 1.5, dom_x[1] + 1.5)
ax.set_ylim(dom_y[0] - 0.002, dom_y[1] + 0.004)
guardar_fig("b8_region")
plt.show()

# %% [markdown]
# ### Figura 2: sólido bajo $z=f(x,y)$ sobre $R$
# El sólido está limitado por abajo por el plano $z=0$, por los lados por las cuatro paredes verticales sobre el borde de $R$ y por arriba por la superficie.
# Su volumen es $\iint_R f\,dA$ (aquí $f>0$ sobre todo $R$). El eje $z$ empieza en 0, sin recortar.

# %%
nx, ny = 40, 40
xs = np.linspace(x1f, x2f, nx)
ys = np.linspace(y1f, y2f, ny)
XX, YY = np.meshgrid(xs, ys)
ZZ = f_modelo(beta, XX, YY)

fig = plt.figure(figsize=(9.5, 7))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(XX, YY, ZZ, cmap="viridis", alpha=0.85, edgecolor="none", rstride=1, cstride=1, zorder=2)
paredes = []
# paredes en x = x1, x = x2 (dependen de y) y en y = y1, y = y2 (dependen de x)
for xc in (x1f, x2f):
    top = [(xc, yy, float(f_modelo(beta, xc, yy))) for yy in ys]
    paredes.append(top + [(xc, yy, 0.0) for yy in ys[::-1]])
for yc in (y1f, y2f):
    top = [(xx, yc, float(f_modelo(beta, xx, yc))) for xx in xs]
    paredes.append(top + [(xx, yc, 0.0) for xx in xs[::-1]])
ax.add_collection3d(Poly3DCollection(paredes, facecolors="#9ecae1", edgecolors="#08519c", linewidths=0.8, alpha=0.35))
base = [(x1f, y1f, 0), (x2f, y1f, 0), (x2f, y2f, 0), (x1f, y2f, 0)]
ax.add_collection3d(Poly3DCollection([base], facecolors="#cccccc", edgecolors="k", linewidths=1.0, alpha=0.5))
for l, col in COLOR_LADO.items():
    m = en_R & (lado == l)
    ax.scatter(x[m], y[m], z[m], c=col, s=34, edgecolor="k", lw=0.5, depthshade=False, zorder=10, label=f"$z_i$ observados (nota sobre {l})")
ax.set_xlabel("x: palabras por oración", labelpad=8)
ax.set_ylabel("y: frecuencia de términos", labelpad=10)
ax.set_zlabel("z = f(x, y)", labelpad=4)
ax.set_xlim(x1f, x2f); ax.set_ylim(y1f, y2f); ax.set_zlim(0, 0.65)
ax.set_box_aspect((1.5, 1.0, 0.8))
ax.set_xticks([15, 20, 25, 30])
ax.set_yticks([0.01, 0.015, 0.02, 0.025, 0.03])
ax.set_yticklabels(["0.010", "0.015", "0.020", "0.025", "0.030"])
ax.tick_params(axis="x", pad=-2)
ax.view_init(elev=24, azim=-52)
ax.set_title(f"Sólido bajo $z=f(x,y)$ sobre R: volumen = {I_val:.4f}, altura promedio = {f_prom:.4f}")
ax.legend(loc="upper left", fontsize=8)
guardar_fig("b8_solido")
plt.show()

# %% [markdown]
# ## Resumen y guardado de resultados

# %%
guardar_resultados("bloque8", {
    "beta": beta,
    "region": {"x": [x1f, x2f], "y": [y1f, y2f], "area": float(area), "dominio_x": dom_x, "dominio_y": dom_y,
               "contenida": bool(dentro_x and dentro_y)},
    "n_en_R": int(en_R.sum()), "docs_en_R": [str(meta["Documento"][i]) for i in np.where(en_R)[0]],
    "docs_fuera_R": [str(meta["Documento"][i]) for i in np.where(~en_R)[0]],
    "integral_interna_dy": {"x2": p2, "x1": p1, "x0": p0},
    "integral_interna_dx": {"y2": q2, "y1": q1, "y0": q0},
    "I_dydx": float(I_dydx), "I_dxdy": float(I_dxdy), "I_dblquad": I_num, "err_dblquad": err_num,
    "coinciden_exacto": bool(sp.simplify(I_dydx - I_dxdy) == 0),
    "aportes": aportes, "exterior_dydx": ext_dydx, "exterior_dxdy": ext_dxdy,
    "f_prom": f_prom, "f_centro": f_centro, "f_min_R": Fg.min(), "f_max_R": Fg.max(),
    "z_prom_30": z_prom_30, "z_prom_R": z_prom_R,
    "dif_fprom_z30": f_prom - z_prom_30, "dif_fprom_zR": f_prom - z_prom_R,
    "media_ajustados_30": ajust.mean(), "media_ajustados_R": ajust[en_R].mean(),
    "centroide_docs_R": [x[en_R].mean(), y[en_R].mean()], "centro_R": [(x1f + x2f) / 2, (y1f + y2f) / 2],
    "residuo_medio_R": np.mean(z[en_R] - ajust[en_R]),
    "efecto_muestreo": efecto_muestreo, "efecto_residuo": efecto_residuo, "dif_zR_fprom": z_prom_R - f_prom,
    "z_prom_fuera": z[~en_R].mean(), "n_fuera": int((~en_R).sum()),
    "n_fuera_y_bajo": int((y[~en_R] < y1f).sum()), "n_R_y_bajo_centro": int((y[en_R] < (y1f + y2f) / 2).sum()),
    "z_min_R": z[en_R].min(), "z_max_R": z[en_R].max(),
    "z_min_30": z.min(), "z_max_30": z.max(),
})
print("Resultados guardados en resultados/bloque8.json")
