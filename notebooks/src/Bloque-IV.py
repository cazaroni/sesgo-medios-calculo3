# %% [markdown]
# # Bloque IV: sucesiones, continuidad y una función discontinua
# Se usa el modelo $f(x,y)=a+bx+cy+dx^2+exy+gy^2$ ajustado en el Bloque III sobre los 30 puntos $P_i=(x_i,y_i,z_i)$,
# donde $x$ es la longitud promedio de oración, $y$ la frecuencia relativa de los términos de encuadre y $z$ la diversidad léxica.
#
# **Nota de escala.** $x$ está en decenas y $y$ en centésimas, así que los pasos de las sucesiones y las gráficas deben respetar
# esa diferencia de unas $10^3$ veces. Para no confundir el coeficiente $c$ del modelo con la constante del problema 3,
# el nivel de $H$ se llama $c_0$.

# %%
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from comun import caracteristicas, ajustar_modelo, f_modelo, guardar_fig, guardar_resultados

x, y, z = caracteristicas()
beta = ajustar_modelo()
a, b, c, d, e, g = beta
xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
print("Coeficientes (a, b, c, d, e, g) =", beta)
print(f"R = [{xmin:.6f}, {xmax:.6f}] x [{ymin:.7f}, {ymax:.7f}]")


def f(X, Y):
    return f_modelo(beta, X, Y)


# %% [markdown]
# ## Problema 1: sucesiones que convergen a $(x_0,y_0)$
# Se elige $(x_0,y_0)$ como el **punto medio** de la región $R=[x_{\min},x_{\max}]\times[y_{\min},y_{\max}]$.
# Se consideran dos sucesiones que llegan por direcciones distintas:
#
# $$(x_n,y_n)=\left(x_0+\tfrac1n,\;y_0\right),\qquad
# (x_n,y_n)=\left(x_0-\tfrac1n,\;y_0+\tfrac{\delta}{n}\right),\quad \delta=0.001 .$$
#
# El paso en $y$ es $\delta=0.001$ (y no $1$) porque $y$ vive en $[0.003,\,0.032]$. Ambas cumplen $(x_n,y_n)\to(x_0,y_0)$ porque $1/n\to0$.
# Como $f$ es un polinomio de grado 2, al sustituir $(x_0+h/n,\;y_0+k/n)$ el resultado es exactamente
# $f(x_0,y_0)+\alpha/n+\beta/n^2$, con
# $$\alpha = h\,f_x(x_0,y_0)+k\,f_y(x_0,y_0),\qquad \beta = d\,h^2+e\,hk+g\,k^2 .$$
# Se deduce con sympy con coeficientes simbólicos.

# %%
x0, y0 = (xmin + xmax) / 2, (ymin + ymax) / 2
f0 = f(x0, y0)
delta = 0.001
print(f"(x0, y0) = ({x0:.6f}, {y0:.6f}),  f(x0, y0) = {f0:.6f}")

# Deducción simbólica general: f(x0 + h t, y0 + k t) - f(x0, y0) = alpha t + beta t^2, con t = 1/n
A, B, C, D, E, G, X0, Y0, h, k, t = sp.symbols("a b c d e g x_0 y_0 h k t", real=True)
fs = lambda X, Y: A + B * X + C * Y + D * X**2 + E * X * Y + G * Y**2
poly = sp.Poly(sp.expand(fs(X0 + h * t, Y0 + k * t) - fs(X0, Y0)), t)
alpha_s = sp.factor(poly.coeff_monomial(t))
beta_s = sp.factor(poly.coeff_monomial(t**2))
print("alpha =", alpha_s)
print("beta  =", beta_s)
assert poly.degree() == 2 and sp.simplify(poly.coeff_monomial(1)) == 0

# Valores numéricos para cada sucesión
num = {A: a, B: b, C: c, D: d, E: e, G: g, X0: x0, Y0: y0}
sucesiones = {
    "1": dict(h=1.0, k=0.0),
    "2": dict(h=-1.0, k=delta),
}
fx0 = b + 2 * d * x0 + e * y0
fy0 = c + e * x0 + 2 * g * y0
res = {}
for nombre, s in sucesiones.items():
    al = float(alpha_s.subs(num).subs({h: s["h"], k: s["k"]}))
    be = float(beta_s.subs(num).subs({h: s["h"], k: s["k"]}))
    res[nombre] = (al, be)
    print(f"Sucesión {nombre}: f(x_n,y_n) = {f0:.6f} + ({al:.6f})/n + ({be:.6f})/n^2")
print(f"f_x(x0,y0) = {fx0:.6f},  f_y(x0,y0) = {fy0:.6f}")

# Límites con sympy: f(x_n,y_n) como función de n
n_s = sp.symbols("n", positive=True)
limites = {}
for nombre, s in sucesiones.items():
    expr = fs(X0 + s["h"] / n_s, Y0 + s["k"] / n_s).subs(num)
    lim = sp.limit(expr, n_s, sp.oo)
    limites[nombre] = float(lim)
    print(f"Sucesión {nombre}: lim f(x_n,y_n) = {float(lim):.6f}   (f(x0,y0) = {f0:.6f})")
    assert abs(float(lim) - f0) < 1e-12

# %% [markdown]
# ### Tabla de valores y comprobación numérica
# Se compara $f(x_n,y_n)$ evaluado directamente con la fórmula $f(x_0,y_0)+\alpha/n+\beta/n^2$ (coinciden) y se ve el acercamiento a $f(x_0,y_0)$.

# %%
def sucesion(nombre, n):
    s = sucesiones[nombre]
    n = np.asarray(n, float)
    return x0 + s["h"] / n, y0 + s["k"] / n


ns_tabla = np.array([1, 2, 5, 10, 100, 1000, 10000])
filas = []
for nombre in ("1", "2"):
    xn, yn = sucesion(nombre, ns_tabla)
    fn = f(xn, yn)
    al, be = res[nombre]
    assert np.allclose(fn, f0 + al / ns_tabla + be / ns_tabla**2, rtol=0, atol=1e-13)
    for i, nn in enumerate(ns_tabla):
        filas.append({"sucesión": nombre, "n": nn, "x_n": xn[i], "y_n": yn[i], "f(x_n,y_n)": fn[i], "f(x_n,y_n) - f(x0,y0)": fn[i] - f0})
tabla_seq = pd.DataFrame(filas)
tabla_seq.round({"x_n": 6, "y_n": 7, "f(x_n,y_n)": 6, "f(x_n,y_n) - f(x0,y0)": 7})

# %%
# Figura 1: las sucesiones en el plano (región R completa y acercamiento). Escalas distintas en x y en y.
colores = {"1": "#d95f02", "2": "#1b9e77"}
N_PLOT = 30
nn = np.arange(1, N_PLOT + 1)

# Curva de nivel f = f(x0,y0), solo para dibujarla de referencia
gx = np.linspace(x0 - 1.3, x0 + 1.3, 400)
gy = np.linspace(y0 - 0.0016, y0 + 0.0016, 400)
GX, GY = np.meshgrid(gx, gy)

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
ax[0].scatter(x, y, s=18, color="#bbbbbb", label="Datos $(x_i,y_i)$")
ax[0].add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, ec="k", lw=1))
ax[0].plot(*sucesion("1", nn), "o", ms=3, color=colores["1"])
ax[0].plot(*sucesion("2", nn), "o", ms=3, color=colores["2"])
ax[0].plot(x0, y0, "*", ms=14, color="k", label="$(x_0,y_0)$")
ax[0].set_xlabel("$x$ (palabras por oración)")
ax[0].set_ylabel("$y$ (frecuencia relativa de términos)")
ax[0].set_title("Región $R$ y punto $(x_0,y_0)$ (punto medio)")
ax[0].legend(loc="lower right", fontsize=8)

ax[1].contour(GX, GY, f(GX, GY), levels=[f0], colors="k", linestyles="--", linewidths=1)
for nombre, lab in (("1", r"Sucesión 1: $(x_0+1/n,\;y_0)$"), ("2", r"Sucesión 2: $(x_0-1/n,\;y_0+0.001/n)$")):
    xs, ys = sucesion(nombre, nn)
    ax[1].plot(xs, ys, "-o", ms=4, lw=0.8, color=colores[nombre], label=lab)
    for i in (0, 1, 3):
        ax[1].annotate(f"$n={i+1}$", (xs[i], ys[i]), textcoords="offset points", xytext=(0, 8 if nombre == "1" else -14), ha="center", fontsize=8, color=colores[nombre])
ax[1].plot(x0, y0, "*", ms=15, color="k", zorder=5, label="$(x_0,y_0)$")
ax[1].plot([], [], "k--", lw=1, label=r"$f(x,y)=f(x_0,y_0)$")
ax[1].set_xlim(x0 - 1.3, x0 + 1.3)
ax[1].set_ylim(y0 - 0.0016, y0 + 0.0016)
ax[1].set_xlabel("$x$")
ax[1].set_ylabel("$y$")
ax[1].set_title("Acercamiento: las dos sucesiones llegan por direcciones distintas")
ax[1].legend(loc="lower right", fontsize=8)
guardar_fig("b4_sucesiones")
plt.show()

# %%
# Figura 2: f(x_n, y_n) contra n y rapidez de la convergencia
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
n_corto = np.arange(1, 41)
n_largo = np.logspace(0, 4, 200)
for nombre in ("1", "2"):
    ax[0].plot(n_corto, f(*sucesion(nombre, n_corto)), "o-", ms=4, lw=0.8, color=colores[nombre], label=f"Sucesión {nombre}")
    ax[1].loglog(n_largo, np.abs(f(*sucesion(nombre, n_largo)) - f0), color=colores[nombre], label=f"Sucesión {nombre}")
ax[0].axhline(f0, color="k", ls="--", lw=1, label=r"$f(x_0,y_0)$")
ax[0].set_xlabel("$n$")
ax[0].set_ylabel("$f(x_n,y_n)$")
ax[0].set_title(r"$f(x_n,y_n)\to f(x_0,y_0)$ por ambas sucesiones")
ax[0].legend(fontsize=8)
ref = 1e-3 / n_largo
ax[1].loglog(n_largo, ref, "k:", lw=1, label=r"referencia $\propto 1/n$")
ax[1].set_xlabel("$n$")
ax[1].set_ylabel(r"$|f(x_n,y_n)-f(x_0,y_0)|$")
ax[1].set_title("El error decrece como $1/n$ (término lineal dominante)")
ax[1].legend(fontsize=8)
guardar_fig("b4_convergencia")
plt.show()

# %% [markdown]
# ## Problema 2: continuidad del modelo
# $f$ es un polinomio en $x$ y $y$: suma de los monomios $1,\ x,\ y,\ x^2,\ xy,\ y^2$ multiplicados por constantes.
# Las funciones constantes y las proyecciones $(x,y)\mapsto x$, $(x,y)\mapsto y$ son continuas, y la suma y el producto de funciones
# continuas son continuas. Por tanto $f$ es continua en todo $\mathbb{R}^2$, y en particular en $R$.
# Entonces, para todo $(x_0,y_0)\in R$ y toda sucesión $(x_n,y_n)\to(x_0,y_0)$ se tiene $f(x_n,y_n)\to f(x_0,y_0)$,
# que es lo que se observó con las dos sucesiones del problema 1.

# %% [markdown]
# ## Problema 3: la función $H$ y su discontinuidad
# $$H(x,y)=\begin{cases}1,& f(x,y)\ge c_0\\ 0,& f(x,y)<c_0\end{cases}\qquad c_0=f(x_0,y_0).$$
# Con este nivel, el punto $(x_0,y_0)$ queda exactamente sobre la frontera entre las dos regiones.
# $H$ solo puede ser discontinua donde $f=c_0$ (en los puntos con $f>c_0$ o $f<c_0$, la continuidad de $f$ mantiene el signo en un entorno).
# La curva de nivel es
# $$(a-c_0)+bx+cy+dx^2+exy+gy^2=0 .$$
# Es una cónica con discriminante $e^2-4dg$; si es negativo, es una elipse.
# Además, $f$ tiene un único punto crítico $(x_c,y_c)$, que es un mínimo local, así que $f(x,y)=f_{\min}+Q(x-x_c,\,y-y_c)$
# con $Q(u,v)=du^2+euv+gv^2$ definida positiva. Entonces $f=c_0$ es la elipse $Q=K$ con $K=c_0-f(x_c,y_c)>0$.
#
# **Dónde es discontinua $H$.** Si $f(p)\neq c_0$, la continuidad de $f$ da un entorno de $p$ donde $f-c_0$ conserva el signo y $H$ es constante.
# Si $f(p)=c_0$ y $\nabla f(p)\neq 0$, en todo entorno de $p$ hay puntos con $f>c_0$ y puntos con $f<c_0$, así que $H$ toma los valores 0 y 1 arbitrariamente cerca de $p$ y no es continua en $p$.
# Como el único punto crítico es el mínimo (donde $f<c_0$), todos los puntos de la elipse cumplen $\nabla f\neq 0$: **$H$ es discontinua exactamente sobre la elipse**.

# %%
c0 = f0
coef_nivel = {"const": a - c0, "x": b, "y": c, "x2": d, "xy": e, "y2": g}
print("Curva f(x,y) = c0:")
print(f"  {a - c0:.6f} + ({b:.6f}) x + ({c:.6f}) y + ({d:.6f}) x^2 + ({e:.6f}) xy + ({g:.6f}) y^2 = 0")
disc = e**2 - 4 * d * g
print(f"Discriminante e^2 - 4dg = {disc:.6f}  ->", "elipse" if disc < 0 else "otra cónica")

# Punto crítico (centro de la elipse): resolver grad f = 0
M = np.array([[2 * d, e], [e, 2 * g]])
xc, yc = np.linalg.solve(M, [-b, -c])
f_min = f(xc, yc)
K = c0 - f_min
det_Q = d * g - e**2 / 4
u_max = np.sqrt(K * g / det_Q)
v_max = np.sqrt(K * d / det_Q)
area_elipse = np.pi * K / np.sqrt(det_Q)
area_R = (xmax - xmin) * (ymax - ymin)
dentro = (xmin <= xc - u_max) and (xc + u_max <= xmax) and (ymin <= yc - v_max) and (yc + v_max <= ymax)
print(f"Punto crítico = ({xc:.6f}, {yc:.6f}), f_min = {f_min:.6f}, K = c0 - f_min = {K:.6f}")
print(f"Elipse: x en [{xc-u_max:.4f}, {xc+u_max:.4f}], y en [{yc-v_max:.6f}, {yc+v_max:.6f}], completamente dentro de R: {dentro}")
print(f"Área de la elipse = {area_elipse:.6f}, área de R = {area_R:.6f}, fracción de R con H=0: {area_elipse/area_R:.4f}")

# Puntos de la elipse f = c0 (factorización de Cholesky de la forma cuadrática Q) y gradiente sobre ella
theta = np.linspace(0, 2 * np.pi, 400)
L = np.linalg.cholesky(np.array([[d, e / 2], [e / 2, g]]))
uv = np.linalg.solve(L.T, np.sqrt(K) * np.vstack([np.cos(theta), np.sin(theta)]))
ex, ey = xc + uv[0], yc + uv[1]
assert np.allclose(f(ex, ey), c0)
# y se normaliza |grad f| con el paso de cada variable para que sea comparable
grad_norm = np.hypot(b + 2 * d * ex + e * ey, c + e * ex + 2 * g * ey)
print(f"|grad f| sobre la elipse: mínimo = {grad_norm.min():.6f} > 0, máximo = {grad_norm.max():.6f}")
print("El único punto crítico es el mínimo (f = f_min < c0), que no está sobre la curva; en toda la curva grad f != 0.")

# Comprobación numérica con una malla fina
NG = 1500
GXr, GYr = np.meshgrid(np.linspace(xmin, xmax, NG), np.linspace(ymin, ymax, NG))
frac_cero_malla = float((f(GXr, GYr) < c0).mean())
print(f"Fracción de la malla con H=0: {frac_cero_malla:.4f}")

# %% [markdown]
# ### $H$ a lo largo de las dos sucesiones
# Como $(x_0,y_0)$ está sobre la curva $f=c_0$, la forma en que cada sucesión se acerca decide en qué región cae.
# Con $f(x_n,y_n)-c_0=\alpha/n+\beta/n^2$, el signo de $\alpha$ manda para $n$ grande:
# si $\alpha>0$ entonces $H(x_n,y_n)=1$, y si $\alpha<0$ entonces $H(x_n,y_n)=0$.

# %%
def H(X, Y):
    return (f(X, Y) >= c0).astype(float)


n_grande = np.arange(1, 20001)
H1 = H(*sucesion("1", n_grande))
H2 = H(*sucesion("2", n_grande))
# primer n a partir del cual H queda constante
def n_estable(Hn):
    cambios = np.where(Hn != Hn[-1])[0]
    return int(cambios[-1] + 2) if len(cambios) else 1


print(f"Sucesión 1: alpha = {res['1'][0]:.6f} > 0, H(x_n,y_n) = {H1[-1]:.0f} para todo n >= {n_estable(H1)}")
print(f"Sucesión 2: alpha = {res['2'][0]:.6f} < 0, H(x_n,y_n) = {H2[-1]:.0f} para todo n >= {n_estable(H2)}")
print(f"H(x0,y0) = {H(x0, y0):.0f}")
print("Los límites de H por las dos sucesiones son distintos, así que H no tiene límite en (x0,y0): H es discontinua ahí.")

# Raíces de f(x, y0) = c0: una es x0 y la otra es el otro cruce de la elipse con la recta y = y0
r_poly = np.sort(np.roots([d, b + e * y0, a + c * y0 + g * y0**2 - c0]).real)
print("Cruces de la elipse con y = y0:", r_poly, "(uno de ellos es x0 =", x0, ")")

# %% [markdown]
# ## Problema 4: gráficas de $f$ y de $H$
# La figura de $f$ muestra la superficie sobre $R$ con la curva $f=c_0$ marcada sobre ella.
# En la figura de $H$, la parte izquierda es la gráfica de $H$ sobre $R$ (dos mesetas, a altura 0 y a altura 1),
# y la derecha es el mapa de las regiones con la curva donde ocurre la discontinuidad.

# %%
# Figura 3: superficie z = f(x,y) sobre R con la curva de nivel c0
NS = 120
SX, SY = np.meshgrid(np.linspace(xmin, xmax, NS), np.linspace(ymin, ymax, NS))
SF = f(SX, SY)

fig = plt.figure(figsize=(9.5, 6.2))
ax = fig.add_subplot(projection="3d", computed_zorder=False)
surf = ax.plot_surface(SX, SY, SF, cmap="viridis", linewidth=0, antialiased=False, alpha=0.85, rcount=NS, ccount=NS, zorder=1)
ax.plot(ex, ey, np.full_like(ex, c0), color="k", lw=2.4, zorder=5)
ax.scatter([x0], [y0], [f0], color="red", s=70, edgecolor="k", depthshade=False, zorder=10)
ax.scatter([xc], [yc], [f_min], color="white", edgecolor="k", s=60, depthshade=False, zorder=10)
ax.set_xlabel("$x$ (palabras por oración)", labelpad=8)
ax.set_ylabel("$y$ (frec. relativa)", labelpad=10)
ax.set_zlabel("$z=f(x,y)$", labelpad=10)
ax.set_box_aspect((1.4, 1, 0.8))
ax.view_init(elev=24, azim=-58)
ax.set_title("Superficie $z=f(x,y)$ sobre $R$\ncurva $f=c_0$ (negro), $(x_0,y_0,f_0)$ (rojo), mínimo de $f$ (blanco)")
fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.12, label="$f(x,y)$")
guardar_fig("b4_superficie_f")
plt.show()

# %%
# Figura 4: gráfica de H (3D, dos mesetas) y mapa de regiones con la curva de discontinuidad
HH = H(SX, SY)
fig = plt.figure(figsize=(14, 6.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=0.32)
ax3 = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
ax3.plot_surface(SX, SY, np.where(HH == 1, 1.0, np.nan), color="#f4a261", linewidth=0, antialiased=False, alpha=0.9, rcount=NS, ccount=NS, zorder=1)
ax3.plot_surface(SX, SY, np.where(HH == 0, 0.0, np.nan), color="#2a6f97", linewidth=0, antialiased=False, alpha=0.95, rcount=NS, ccount=NS, zorder=1)
ax3.plot(ex, ey, np.zeros_like(ex), color="k", lw=2, zorder=5)
ax3.plot(ex, ey, np.ones_like(ex), color="k", lw=2, zorder=5)
ax3.set_xlabel("$x$", labelpad=8)
ax3.set_ylabel("$y$", labelpad=10)
ax3.set_zlabel("$H(x,y)$", labelpad=4)
ax3.set_zticks([0, 1])
ax3.set_box_aspect((1.4, 1, 0.7))
ax3.view_init(elev=24, azim=-58)
ax3.set_title("Gráfica de $H$: dos mesetas, $H=0$ y $H=1$")

ax2 = fig.add_subplot(gs[1])
FX, FY = np.meshgrid(np.linspace(xmin, xmax, 800), np.linspace(ymin, ymax, 800))
ax2.contourf(FX, FY, f(FX, FY), levels=[-np.inf, c0, np.inf], colors=["#2a6f97", "#f4a261"])
ax2.plot(ex, ey, color="k", lw=2)
ax2.plot(x0, y0, "*", ms=15, color="red", mec="k", zorder=5)
ax2.plot(xc, yc, "o", ms=7, color="white", mec="k", zorder=5)
ax2.scatter(x, y, s=14, color="k", alpha=0.45, zorder=4)
ax2.set_xlim(xmin, xmax)
ax2.set_ylim(ymin, ymax)
ax2.set_xlabel("$x$ (palabras por oración)")
ax2.set_ylabel("$y$ (frecuencia relativa de términos)")
ax2.set_title("Regiones de $H$ y conjunto de discontinuidad")
ax2.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, color="#2a6f97", label=r"$H=0$  ($f<c_0$)"),
    plt.Rectangle((0, 0), 1, 1, color="#f4a261", label=r"$H=1$  ($f\geq c_0$)"),
    Line2D([], [], color="k", lw=2, label=r"curva $f=c_0$ (discontinuidad)"),
    Line2D([], [], marker="*", color="red", mec="k", ls="", ms=11, label="$(x_0,y_0)$"),
    Line2D([], [], marker="o", color="white", mec="k", ls="", label="mínimo de $f$"),
    Line2D([], [], marker="o", color="k", alpha=0.45, ls="", ms=4, label="datos $(x_i,y_i)$"),
], loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.5, frameon=False)
guardar_fig("b4_H")
plt.show()

# %%
# Figura 5: diferencia entre f y H a lo largo de la recta y = y0
xs_corte = np.linspace(xmin, xmax, 2000)
fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
ax[0].plot(xs_corte, f(xs_corte, y0), color="#1f5fa8", lw=2)
ax[0].axhline(c0, color="k", ls="--", lw=1, label=r"$c_0=f(x_0,y_0)$")
ax[0].set_ylabel(r"$f(x,y_0)$")
ax[0].set_title(r"Corte $y=y_0$: $f$ es continua, $H$ salta en los puntos donde $f=c_0$")
for r in r_poly:
    for axx in ax:
        axx.axvline(r, color="gray", ls=":", lw=1)
ax[0].legend(fontsize=8, loc="upper left")
ax[1].plot(xs_corte, H(xs_corte, y0), color="#c1440e", lw=2, drawstyle="steps-post")
ax[1].set_yticks([0, 1])
ax[1].set_ylabel(r"$H(x,y_0)$")
ax[1].set_xlabel("$x$ (palabras por oración)")
guardar_fig("b4_f_vs_H")
plt.show()

# %%
guardar_resultados("bloque4", {
    "coef": {"a": a, "b": b, "c": c, "d": d, "e": e, "g": g},
    "R": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax},
    "x0": x0, "y0": y0, "f0": f0, "delta": delta,
    "fx0": fx0, "fy0": fy0,
    "sucesion1": {"alpha": res["1"][0], "beta": res["1"][1], "limite": limites["1"]},
    "sucesion2": {"alpha": res["2"][0], "beta": res["2"][1], "limite": limites["2"]},
    "tabla_sucesiones": tabla_seq.to_dict(orient="records"),
    "c0": c0,
    "curva_nivel": coef_nivel,
    "discriminante": disc, "tipo_curva": "elipse" if disc < 0 else "otra",
    "punto_critico": [xc, yc], "f_min": f_min, "K": K,
    "elipse": {"x_min": xc - u_max, "x_max": xc + u_max, "y_min": yc - v_max, "y_max": yc + v_max,
               "dentro_de_R": bool(dentro), "area": area_elipse, "area_R": area_R,
               "fraccion_H0": area_elipse / area_R, "fraccion_H0_malla": frac_cero_malla},
    "H_sucesion1": {"valor_final": float(H1[-1]), "n_desde": n_estable(H1)},
    "H_sucesion2": {"valor_final": float(H2[-1]), "n_desde": n_estable(H2)},
    "grad_min_elipse": grad_norm.min(),
    "z_min_R": f_min, "z_max_R": max(f(X_, Y_) for X_ in (xmin, xmax) for Y_ in (ymin, ymax)),
    "H_en_x0y0": float(H(x0, y0)),
    "cruces_y0": r_poly,
})
