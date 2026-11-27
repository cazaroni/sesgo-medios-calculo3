# %% [markdown]
# # Bloque VII: puntos críticos y optimización con restricciones
# Se estudia el modelo cuadrático
# $f(x,y)=a+bx+cy+dx^2+exy+gy^2$ ajustado por mínimos cuadrados en el Bloque VI, donde
# $x$ es la longitud promedio de oración, $y$ la frecuencia relativa de términos de encuadre y $f$ predice la diversidad léxica $z$.
# Todos los números salen del código (`comun.py`); nada se copia a mano.

# %%
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from comun import (cargar, etiquetas, caracteristicas, ajustar_modelo, f_modelo,
                   guardar_fig, guardar_resultados, COLOR_LADO)

df, meta, carac, terminos = cargar()
etq = etiquetas(meta)
x, y, z = caracteristicas()
beta = ajustar_modelo()
a, b, c, d, e, g = beta
lado = meta["Enfoque"].to_numpy()

mx, my = x.mean(), y.mean()
sx, sy = x.std(), y.std()          # desviación estándar poblacional (ddof = 0), como en el Bloque VI
xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
print("a, b, c, d, e, g =", [float(f"{v:.9g}") for v in beta])
print(f"mu_x = {mx:.6f}, sigma_x = {sx:.6f}, mu_y = {my:.6f}, sigma_y = {sy:.6f}")
print(f"R = [{xmin:.6f}, {xmax:.6f}] x [{ymin:.7f}, {ymax:.7f}]")

# %% [markdown]
# ## Problema 1: $\nabla f=\mathbf 0$ y punto crítico
# $f_x = b + 2dx + ey$, $\;f_y = c + ex + 2gy$. Igualando a cero se obtiene el sistema lineal
# $$\begin{pmatrix}2d & e\\ e & 2g\end{pmatrix}\begin{pmatrix}x\\y\end{pmatrix}=\begin{pmatrix}-b\\-c\end{pmatrix}.$$

# %%
X, Y, LAM = sp.symbols("x y lambda", real=True)
A_, B_, C_, D_, E_, G_ = [sp.Float(float(v), 15) for v in beta]
f_sym = A_ + B_ * X + C_ * Y + D_ * X**2 + E_ * X * Y + G_ * Y**2
fx_sym, fy_sym = sp.diff(f_sym, X), sp.diff(f_sym, Y)
print("f_x =", fx_sym)
print("f_y =", fy_sym)

sol_crit = sp.solve([fx_sym, fy_sym], [X, Y], dict=True)
print("Número de soluciones:", len(sol_crit))
xs, ys = float(sol_crit[0][X]), float(sol_crit[0][Y])

# verificación con numpy (regla de Cramer) y con la identidad f* = a + (b x* + c y*)/2
H = np.array([[2 * d, e], [e, 2 * g]])
det_H = np.linalg.det(H)
xs_np, ys_np = np.linalg.solve(H, -np.array([b, c]))
xs_cr, ys_cr = (-2 * g * b + e * c) / det_H, (-2 * d * c + e * b) / det_H
assert np.allclose([xs, ys], [xs_np, ys_np]) and np.allclose([xs, ys], [xs_cr, ys_cr])
fs = float(f_modelo(beta, xs, ys))
assert np.isclose(fs, a + (b * xs + c * ys) / 2)
print(f"Punto crítico: (x*, y*) = ({xs:.6f}, {ys:.7f}),  f(x*, y*) = {fs:.6f}")
print("Gradiente en el punto crítico:", float(fx_sym.subs({X: xs, Y: ys})), float(fy_sym.subs({X: xs, Y: ys})))

# %%
# Región de interés R y malla de la superficie
nm = 70
XX, YY = np.meshgrid(np.linspace(xmin, xmax, nm), np.linspace(ymin, ymax, nm))
FF = f_modelo(beta, XX, YY)
zpiso = min(z.min(), FF.min()) - 0.02


def estilo_3d(ax):
    ax.set_xlabel("$x$: palabras por oración")
    ax.set_ylabel("$y$: frec. relativa de términos")
    ax.set_zlabel("$z=f(x,y)$")
    ax.set_box_aspect((1.35, 1, 0.75))
    ax.tick_params(labelsize=8)
    ax.xaxis.labelpad = 4
    ax.yaxis.labelpad = 8


# El punto crítico más cercano a una nota: distancia en unidades estandarizadas
# (en unidades crudas la distancia sólo "vería" a x, porque y es ~1000 veces menor).
def doc_cercano(px, py):
    dst = np.hypot((x - px) / sx, (y - py) / sy)
    i = int(dst.argmin())
    return i, float(dst[i])


i_cr, dist_cr = doc_cercano(xs, ys)
i_cr_crudo = int(np.hypot(x - xs, y - ys).argmin())
print(f"Nota más cercana (estandarizada): {df.Documento[i_cr]}, d = {dist_cr:.4f}; "
      f"(x, y, z) = ({x[i_cr]:.4f}, {y[i_cr]:.6f}, {z[i_cr]:.4f}); f en esa nota = {f_modelo(beta, x[i_cr], y[i_cr]):.4f}")
print("Nota más cercana (distancia cruda):", df.Documento[i_cr_crudo])

# %%
fig = plt.figure(figsize=(13, 5.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot_surface(XX, YY, FF, cmap="viridis", alpha=0.62, linewidth=0, antialiased=True, rstride=1, cstride=1)
for lab, col in COLOR_LADO.items():
    m = lado == lab
    ax.scatter(x[m], y[m], z[m], color=col, s=14, depthshade=False)
ax.plot([xs, xs], [ys, ys], [zpiso, fs], "k--", lw=1)
ax.scatter([xs], [ys], [fs], color="red", s=90, marker="*", edgecolor="k", zorder=10, depthshade=False)
ax.set_zlim(zpiso, max(z.max(), FF.max()) + 0.02)
estilo_3d(ax)
ax.view_init(elev=24, azim=-58)
ax.set_title("Punto crítico sobre la superficie $z=f(x,y)$")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=COLOR_LADO["Morena"], label="Notas sobre Morena ($z_i$ observada)"),
                   Line2D([], [], marker="o", ls="", color=COLOR_LADO["Oposición"], label="Notas sobre la oposición ($z_i$ observada)"),
                   Line2D([], [], marker="*", ls="", color="red", mec="k", ms=11, label="Mínimo del modelo")],
          loc="upper left", fontsize=8)

ax2 = fig.add_subplot(1, 2, 2)
cs = ax2.contourf(XX, YY, FF, levels=18, cmap="viridis", alpha=0.85)
fig.colorbar(cs, ax=ax2, label="$f(x,y)$", fraction=0.046, pad=0.03)
ax2.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, ec="k", lw=1.2, ls="--"))
for lab, col in COLOR_LADO.items():
    m = lado == lab
    ax2.scatter(x[m], y[m], color=col, s=22, ec="white", lw=0.5, label=f"Notas sobre {lab}")
ax2.plot([xs, x[i_cr]], [ys, y[i_cr]], color="white", lw=1)
ax2.scatter([xs], [ys], color="red", s=130, marker="*", ec="k", zorder=5, label="$(x^*,y^*)$")
ax2.annotate(df.Documento[i_cr], (x[i_cr], y[i_cr]), textcoords="offset points", xytext=(6, 6), fontsize=9, color="white")
ax2.set_xlabel("$x$: palabras por oración")
ax2.set_ylabel("$y$: frec. relativa de términos")
ax2.set_title("Región $R$ (rectángulo punteado), notas y $(x^*,y^*)$")
ax2.legend(fontsize=8, loc="upper right")
plt.tight_layout()
guardar_fig("b7_punto_critico")
plt.show()

# %% [markdown]
# ## Problema 2: Hessiano y clasificación
# $H_f=\begin{pmatrix}f_{xx}&f_{xy}\\f_{xy}&f_{yy}\end{pmatrix}=\begin{pmatrix}2d&e\\e&2g\end{pmatrix}$ es constante porque $f$ es cuadrática.
# Con $\det H_f>0$ y $f_{xx}>0$ la matriz es definida positiva (criterio de Sylvester): mínimo local, y como $H_f$ no depende del punto, mínimo global.

# %%
Hs = sp.hessian(f_sym, (X, Y))
print(Hs)
fxx, fxy, fyy = H[0, 0], H[0, 1], H[1, 1]
traza = np.trace(H)
autoval, autovec = np.linalg.eigh(H)
print(f"f_xx = {fxx:.6e}, f_xy = {fxy:.6f}, f_yy = {fyy:.6f}")
print(f"det H = {det_H:.6f},  traza = {traza:.6f}")
print("Autovalores:", autoval, " cociente:", autoval[1] / autoval[0])
print("Autovector de menor autovalor:", autovec[:, 0])
tipo = "mínimo local (y global)" if det_H > 0 and fxx > 0 else ("máximo local" if det_H > 0 else "punto silla")
print("Clasificación:", tipo)

# Hessiano en las variables estandarizadas (u, v): H_F = diag(sx, sy) H diag(sx, sy), congruente a H
S = np.diag([sx, sy])
H_est = S @ H @ S
autoval_est = np.linalg.eigvalsh(H_est)
print("Hessiano de F(u,v) = f(mu + sigma*(u,v)):\n", H_est, "\nAutovalores:", autoval_est)

# %% [markdown]
# Los autovalores difieren en seis órdenes de magnitud porque $x$ está en palabras y $y$ en proporciones (escalas de 1 a 1000).
# Esto no cambia la clasificación (ambos son positivos). En variables estandarizadas, donde las dos magnitudes son comparables, el Hessiano sigue siendo definido positivo.

# %% [markdown]
# ## Problema 3: pertenencia a la región de interés
# La región de interés es el rectángulo $R=[x_{\min},x_{\max}]\times[y_{\min},y_{\max}]$ de los valores observados en las 30 notas.

# %%
en_R = bool(xmin < xs < xmax and ymin < ys < ymax)
u_s, v_s = (xs - mx) / sx, (ys - my) / sy
print(f"{xmin:.6f} < {xs:.6f} < {xmax:.6f}: {xmin < xs < xmax}")
print(f"{ymin:.7f} < {ys:.7f} < {ymax:.7f}: {ymin < ys < ymax}")
print("(x*, y*) en R:", en_R)
print(f"Coordenadas estandarizadas del punto crítico: u* = {u_s:.4f}, v* = {v_s:.4f}")
print(f"¿Coincide con alguna nota? Nota más cercana {df.Documento[i_cr]} a distancia estandarizada {dist_cr:.4f} "
      f"(|dx| = {abs(x[i_cr] - xs):.4f} palabras, |dy| = {abs(y[i_cr] - ys):.6f})")
print("Fuente y enfoque de esa nota:", meta.Fuente[i_cr], "·", meta.Enfoque[i_cr])
print(f"Distancia estandarizada mínima de (x*, y*) a las 30 notas: {dist_cr:.4f}; "
      f"distancia estandarizada típica entre notas y su centroide: {np.hypot((x - mx) / sx, (y - my) / sy).mean():.4f}")

# %% [markdown]
# ## Problema 4: restricción
# Como $x$ y $y$ tienen escalas muy distintas, se restringe en variables estandarizadas $u=(x-\mu_x)/\sigma_x$, $v=(y-\mu_y)/\sigma_y$ (Bloque VI):
# $$g(x,y)=\frac{x-\mu_x}{\sigma_x}+\frac{y-\mu_y}{\sigma_y}=0\iff u+v=0 .$$
# Describe notas que están tantas desviaciones estándar por encima del promedio en una característica como por debajo en la otra
# (por ejemplo, oraciones más cortas que el promedio compensadas con más términos de encuadre que el promedio).
# Es una recta que pasa por el centroide $(\mu_x,\mu_y)$ con pendiente $-\sigma_y/\sigma_x$.

# %%
def g_rest(px, py):
    return (px - mx) / sx + (py - my) / sy


pend = -sy / sx
def y_recta(px):
    return my + pend * (px - mx)


print(f"mu_x = {mx:.6f}, sigma_x = {sx:.6f}, mu_y = {my:.6f}, sigma_y = {sy:.6f}")
print(f"Recta: y = {my:.6f} + ({pend:.7f})(x - {mx:.6f})")
gx_, gy_ = 1 / sx, 1 / sy
print(f"grad g = (1/sigma_x, 1/sigma_y) = ({gx_:.6f}, {gy_:.4f})")
print(f"g(x*, y*) = {g_rest(xs, ys):.6f}  (el punto crítico NO está sobre la recta)")
print("Notas sobre la recta con |g| < 0.25:", [df.Documento[i] for i in range(30) if abs(g_rest(x[i], y[i])) < 0.25])

# tramo de la recta dentro de R
x_a = mx + (ymax - my) / pend      # la recta corta y = ymax
x_b = mx + (ymin - my) / pend      # y = ymin
x_ini, x_fin = max(xmin, x_a), min(xmax, x_b)
print(f"Tramo de la recta dentro de R: x in [{x_ini:.4f}, {x_fin:.4f}]")

# %% [markdown]
# ## Problema 5: multiplicadores de Lagrange
# $\nabla f=\lambda\nabla g,\; g=0$ con $\nabla g=(1/\sigma_x,\,1/\sigma_y)$ produce el sistema lineal $3\times 3$
# $$\begin{aligned}2dx+ey-\lambda/\sigma_x&=-b\\ ex+2gy-\lambda/\sigma_y&=-c\\ x/\sigma_x+y/\sigma_y&=\mu_x/\sigma_x+\mu_y/\sigma_y.\end{aligned}$$

# %%
eqs = [sp.Eq(fx_sym, LAM / sp.Float(sx, 15)), sp.Eq(fy_sym, LAM / sp.Float(sy, 15)),
       sp.Eq((X - sp.Float(mx, 15)) / sp.Float(sx, 15) + (Y - sp.Float(my, 15)) / sp.Float(sy, 15), 0)]
sol_L = sp.solve(eqs, [X, Y, LAM], dict=True)[0]
xR, yR, lam = float(sol_L[X]), float(sol_L[Y]), float(sol_L[LAM])

# verificación con numpy: forma matricial
M = np.array([[2 * d, e, -gx_], [e, 2 * g, -gy_], [gx_, gy_, 0.0]])
rhs = np.array([-b, -c, mx / sx + my / sy])
xR_np, yR_np, lam_np = np.linalg.solve(M, rhs)
assert np.allclose([xR, yR, lam], [xR_np, yR_np, lam_np])
fR = float(f_modelo(beta, xR, yR))
grad_R = np.array([b + 2 * d * xR + e * yR, c + e * xR + 2 * g * yR])
print(f"(x_R, y_R) = ({xR:.6f}, {yR:.7f}),  lambda = {lam:.6e},  f(x_R, y_R) = {fR:.6f}")
print("g(x_R, y_R) =", g_rest(xR, yR))
print("grad f(x_R, y_R) =", grad_R, "   lambda * grad g =", lam * np.array([gx_, gy_]))
assert np.allclose(grad_R, lam * np.array([gx_, gy_]))
u_R, v_R = (xR - mx) / sx, (yR - my) / sy
print(f"Estandarizadas: u_R = {u_R:.4f}, v_R = {v_R:.4f}  (u + v = {u_R + v_R:.2e})")
print("x_R, y_R dentro de R:", bool(xmin < xR < xmax and ymin < yR < ymax))

# %% [markdown]
# **Condición de segundo orden.** Como $g$ es lineal, el Hessiano del lagrangiano $\mathcal L=f-\lambda g$ es $H_f$.
# La recta tiene dirección $\mathbf d=(1,-\sigma_y/\sigma_x)$ (ya que $\nabla g\cdot\mathbf d=0$). Si $\mathbf d^\top H_f\mathbf d>0$, el punto es mínimo restringido.
# Comprobación independiente: se sustituye $x=\mu_x+t,\ y=\mu_y-(\sigma_y/\sigma_x)t$ en $f$ y se minimiza la función de una variable $\varphi(t)$.

# %%
d_dir = np.array([1.0, -sy / sx])
print("grad g . d =", np.array([gx_, gy_]) @ d_dir)
dHd = float(d_dir @ H @ d_dir)
print(f"d^T H d = {dHd:.6e}  > 0  =>  mínimo restringido")

t = sp.symbols("t", real=True)
phi = sp.expand(f_sym.subs({X: sp.Float(mx, 15) + t, Y: sp.Float(my, 15) - sp.Float(sy / sx, 15) * t}))
t_R = float(sp.solve(sp.diff(phi, t), t)[0])
phi2 = float(sp.diff(phi, t, 2))
print(f"phi'(t) = 0 en t = {t_R:.6f}  =>  x = {mx + t_R:.6f} (Lagrange: {xR:.6f});  phi'' = {phi2:.6e} (= d^T H d)")
assert np.isclose(mx + t_R, xR) and np.isclose(phi2, dHd)

# interpretación de lambda: sensibilidad del mínimo restringido a la altura c de g = c
def minimo_con_c(cc):
    r = np.linalg.solve(M, np.array([-b, -c, mx / sx + my / sy + cc]))
    return float(f_modelo(beta, r[0], r[1]))


h = 1e-4
dfdc = (minimo_con_c(h) - minimo_con_c(-h)) / (2 * h)
print(f"d(f_R)/dc ≈ {dfdc:.6e}  vs  lambda = {lam:.6e}")

# %%
# Figura: la restricción sobre la superficie (3D)
xl = np.linspace(x_ini, x_fin, 200)
yl = y_recta(xl)
zl = f_modelo(beta, xl, yl)

fig = plt.figure(figsize=(11, 6.4))
ax = fig.add_subplot(1, 1, 1, projection="3d")
ax.plot_surface(XX, YY, FF, cmap="viridis", alpha=0.45, linewidth=0, antialiased=True, rstride=1, cstride=1)
ax.plot(xl, yl, np.full_like(xl, zpiso), color="gray", lw=2, label="Recta $g=0$ en el plano $xy$")
ax.plot(xl, yl, zl, color="black", lw=3, label="Restricción elevada: $(x,y(x),f(x,y(x)))$")
ax.plot([xR, xR], [yR, yR], [zpiso, fR], "k--", lw=1)
ax.scatter([xR], [yR], [fR], color="gold", s=110, marker="o", edgecolor="k", zorder=10, depthshade=False,
           label="Mínimo restringido $(x_R,y_R)$")
ax.scatter([xs], [ys], [fs], color="red", s=110, marker="*", edgecolor="k", zorder=10, depthshade=False,
           label="Mínimo no restringido $(x^*,y^*)$")
ax.set_zlim(zpiso, max(z.max(), FF.max()) + 0.02)
estilo_3d(ax)
ax.view_init(elev=26, azim=-52)
ax.set_title("Restricción $u+v=0$ elevada sobre la superficie y su mínimo")
ax.legend(loc="upper left", fontsize=8)
plt.tight_layout()
guardar_fig("b7_lagrange_3d")
plt.show()

# %%
# Figura: curvas de nivel, recta, curva de nivel tangente y gradientes paralelos
uu = np.linspace((xmin - mx) / sx, (xmax - mx) / sx, 300)
vv = np.linspace((ymin - my) / sy, (ymax - my) / sy, 300)
UU, VV = np.meshgrid(uu, vv)
FFu = f_modelo(beta, mx + sx * UU, my + sy * VV)          # F(u,v) = f(S(u,v))
FFx = f_modelo(beta, *np.meshgrid(np.linspace(xmin, xmax, 300), np.linspace(ymin, ymax, 300)))

fig, (axa, axb) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1, 1.15]}, layout="constrained")

# (a) variables originales
Xg, Yg = np.meshgrid(np.linspace(xmin, xmax, 300), np.linspace(ymin, ymax, 300))
cs = axa.contourf(Xg, Yg, FFx, levels=18, cmap="viridis", alpha=0.85)
axa.contour(Xg, Yg, FFx, levels=[fR], colors="white", linewidths=2)
axa.plot(xl, yl, "k-", lw=2)
for lab, col in COLOR_LADO.items():
    m = lado == lab
    axa.scatter(x[m], y[m], color=col, s=18, ec="white", lw=0.4, zorder=3)
axa.scatter([xR], [yR], color="gold", s=90, ec="k", zorder=6)
axa.scatter([xs], [ys], color="red", s=130, marker="*", ec="k", zorder=6)
axa.set_xlabel("$x$: palabras por oración")
axa.set_ylabel("$y$: frec. relativa de términos")
axa.set_title("(a) Variables originales $(x,y)$")
axa.legend(handles=[Line2D([], [], color="k", lw=2, label="$g(x,y)=0$"),
                    Line2D([], [], color="white", lw=2, label="Curva de nivel $f=f(x_R,y_R)$"),
                    Line2D([], [], marker="o", ls="", color="gold", mec="k", label="$(x_R,y_R)$"),
                    Line2D([], [], marker="*", ls="", color="red", mec="k", ms=10, label="$(x^*,y^*)$")],
           fontsize=8, loc="upper right", facecolor="#555", labelcolor="white")

# (b) variables estandarizadas: ahí los gradientes se ven paralelos
cs = axb.contourf(UU, VV, FFu, levels=18, cmap="viridis", alpha=0.85)
fig.colorbar(cs, ax=axb, label="$f$", fraction=0.046, pad=0.02)
axb.contour(UU, VV, FFu, levels=[fR], colors="white", linewidths=2)
ul = np.array([uu[0], uu[-1]])
axb.plot(ul, -ul, "k-", lw=2)
axb.set_ylim(vv[0], vv[-1]); axb.set_xlim(uu[0], uu[-1])
us_, vs_ = (x - mx) / sx, (y - my) / sy
for lab, col in COLOR_LADO.items():
    m = lado == lab
    axb.scatter(us_[m], vs_[m], color=col, s=18, ec="white", lw=0.4, zorder=3)
axb.scatter([u_R], [v_R], color="gold", s=90, ec="k", zorder=6)
axb.scatter([u_s], [v_s], color="red", s=130, marker="*", ec="k", zorder=6)
# ∇g = (1, 1) y ∇F = (sigma_x f_x, sigma_y f_y) = lambda (1, 1); se dibujan con longitudes de ilustración
axb.annotate("", xy=(u_R + 0.75 / np.sqrt(2), v_R + 0.75 / np.sqrt(2)), xytext=(u_R, v_R),
             arrowprops=dict(arrowstyle="-|>", color="black", lw=2.2), zorder=7)
axb.annotate("", xy=(u_R + 0.5 / np.sqrt(2), v_R + 0.5 / np.sqrt(2)), xytext=(u_R, v_R),
             arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=2.2), zorder=8)
axb.text(u_R + 0.62, v_R + 0.68, r"$\nabla g=(1,1)$", fontsize=11, color="black",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
axb.text(u_R + 0.62, v_R + 0.05, r"$\nabla F=\lambda\nabla g$", fontsize=11, color="#d62728",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
axb.text(1.2, -1.25, "$u+v=0$", fontsize=10, color="black",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
axb.set_aspect("equal")
axb.set_xlabel("$u=(x-\\mu_x)/\\sigma_x$")
axb.set_ylabel("$v=(y-\\mu_y)/\\sigma_y$")
axb.set_title("(b) Variables estandarizadas $(u,v)$")
guardar_fig("b7_lagrange_contornos")
plt.show()

# %% [markdown]
# En (b) la recta $u+v=0$ y la curva de nivel (blanca) por $(u_R,v_R)$ se tocan sin cruzarse (tangencia), y los gradientes
# $\nabla g=(1,1)$ y $\nabla F=(\sigma_x f_x,\sigma_y f_y)=\lambda(1,1)$ son paralelos y perpendiculares a la recta.
# En (a) la tangencia se conserva (un reescalamiento de ejes preserva tangencias), pero los ángulos no, por la diferencia de escalas.

# %%
# Verificación numérica de ∇F = λ (1, 1) y de la tangencia
gradF_R = np.array([sx * grad_R[0], sy * grad_R[1]])
print("grad F(u_R, v_R) =", gradF_R, " lambda * (1, 1) =", lam * np.ones(2))
assert np.allclose(gradF_R, lam)
# producto escalar de ∇f con la dirección de la recta (derivada direccional nula)
print("grad f . d =", grad_R @ d_dir)

# %% [markdown]
# ## Problema 6: comparación entre el mínimo no restringido y el restringido

# %%
dif_f = fR - fs
# calidad del ajuste, para poner la brecha en perspectiva
res = z - f_modelo(beta, x, y)
rmse = float(np.sqrt(np.mean(res**2)))
r2 = float(1 - np.sum(res**2) / np.sum((z - z.mean()) ** 2))
print(f"RMSE del ajuste = {rmse:.4f}, R^2 = {r2:.4f}, desviación estándar de z = {z.std():.4f}")
dist_est = float(np.hypot(u_R - u_s, v_R - v_s))
c_star = g_rest(xs, ys)
print(f"No restringido:  (x*, y*) = ({xs:.4f}, {ys:.6f})  f = {fs:.6f}  (u*, v*) = ({u_s:.4f}, {v_s:.4f})")
print(f"Restringido:     (x_R, y_R) = ({xR:.4f}, {yR:.6f})  f = {fR:.6f}  (u_R, v_R) = ({u_R:.4f}, {v_R:.4f})")
print(f"f(x_R, y_R) - f(x*, y*) = {dif_f:.6e}  ({100 * dif_f / fs:.3f} % de f*)")
print(f"Rango observado de z: [{z.min():.4f}, {z.max():.4f}] (amplitud {z.max() - z.min():.4f}); "
      f"la diferencia es {100 * dif_f / (z.max() - z.min()):.2f} % de esa amplitud")
print(f"Distancia entre los puntos: |dx| = {abs(xR - xs):.4f} palabras, |dy| = {abs(yR - ys):.6f}; "
      f"distancia estandarizada = {dist_est:.4f}")
# identidad de la brecha: f_R - f* = (1/2)(p_R - p*)^T H (p_R - p*) = -(1/2) lambda g(x*, y*)
dp = np.array([xR - xs, yR - ys])
print(f"(1/2) dp^T H dp = {0.5 * dp @ H @ dp:.6e};  -(1/2) lambda g(x*, y*) = {-0.5 * lam * c_star:.6e}")
assert np.isclose(dif_f, 0.5 * dp @ H @ dp) and np.isclose(dif_f, -0.5 * lam * c_star)
i_R, dist_R = doc_cercano(xR, yR)
print(f"Nota más cercana a (x_R, y_R): {df.Documento[i_R]} (d est. = {dist_R:.4f}); a (x*, y*): {df.Documento[i_cr]} (d est. = {dist_cr:.4f})")
print("f restringido >= f no restringido:", fR >= fs)

# %%
# Figura comparativa: planta (u, v) y perfil de f sobre la recta
tt = np.linspace(uu[0], uu[-1], 400)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.15, 1]}, layout="constrained")

cs = axa.contourf(UU, VV, FFu, levels=18, cmap="viridis", alpha=0.85)
axa.contour(UU, VV, FFu, levels=[fR], colors="white", linewidths=1.8)
axa.plot(ul, -ul, "k-", lw=2, label="$u+v=0$")
axa.plot([u_s, u_R], [v_s, v_R], color="white", ls=":", lw=1.5)
axa.scatter([u_R], [v_R], color="gold", s=100, ec="k", zorder=6, label=f"Restringido: $f={fR:.4f}$")
axa.scatter([u_s], [v_s], color="red", s=150, marker="*", ec="k", zorder=6, label=f"No restringido: $f={fs:.4f}$")
axa.set_xlim(uu[0], uu[-1]); axa.set_ylim(vv[0], vv[-1]); axa.set_aspect("equal")
axa.set_xlabel("$u=(x-\\mu_x)/\\sigma_x$")
axa.set_ylabel("$v=(y-\\mu_y)/\\sigma_y$")
axa.set_title("(a) Posición de los dos extremos en el plano estandarizado")
axa.legend(fontsize=8, loc="upper right")
fig.colorbar(cs, ax=axa, label="$f$", fraction=0.046, pad=0.02)

# (b) f a lo largo de la recta: φ(t), con x = mx + sx*t, y = my - sy*t
phi_t = f_modelo(beta, mx + sx * tt, my - sy * tt)
axb.plot(tt, phi_t, color="black", lw=2, label=r"$f$ sobre la recta $u+v=0$")
axb.axhline(fs, color="red", ls="--", label=f"Mínimo global $f(x^*,y^*)={fs:.4f}$")
axb.scatter([u_R], [fR], color="gold", s=100, ec="k", zorder=6, label=f"Mínimo restringido $f(x_R,y_R)={fR:.4f}$")
axb.annotate("", xy=(u_R, fs), xytext=(u_R, fR), arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.5))
axb.text(u_R + 0.05, 0.5 * (fs + fR), f"brecha $={dif_f:.4f}$", fontsize=10, color="dimgray", va="center")
axb.set_xlim(-1.15, 0.4)
axb.set_ylim(fs - 0.0008, fs + 0.0085)
axb.set_xlabel("$t=u$ (posición a lo largo de la recta, con $v=-t$)")
axb.set_ylabel("$f$ sobre la recta")
axb.set_title("(b) El mínimo sobre la recta no baja del mínimo global")
axb.legend(fontsize=8, loc="upper center")
axb.set_title("(b) Zoom de $f$ sobre la recta: el mínimo restringido no baja del global")
guardar_fig("b7_comparacion")
plt.show()

# %% [markdown]
# **Lectura.** El mínimo global del modelo (sin restricción) está fuera de la recta $u+v=0$ ($g(x^*,y^*)\ne 0$), así que al imponerla el mínimo sube un poco:
# $f(x_R,y_R)>f(x^*,y^*)$. Ambos son propiedades de la superficie ajustada $f$ (un modelo de la diversidad léxica en función de $x$ y $y$);
# un valor más alto o más bajo de $f$ no significa que un texto sea "mejor" o "peor", sólo describe cómo se comporta la característica modelada.

# %%
guardar_resultados("bloque7", {
    "coeficientes": {"a": a, "b": b, "c": c, "d": d, "e": e, "g": g},
    "momentos": {"mu_x": mx, "sigma_x": sx, "mu_y": my, "sigma_y": sy},
    "R": {"x_min": xmin, "x_max": xmax, "y_min": ymin, "y_max": ymax},
    "z_rango": [z.min(), z.max()],
    "fx": str(fx_sym), "fy": str(fy_sym),
    "critico": {"x": xs, "y": ys, "f": fs, "u": u_s, "v": v_s},
    "hessiano": {"fxx": fxx, "fxy": fxy, "fyy": fyy, "det": det_H, "traza": traza,
                 "autovalores": autoval, "cociente_autovalores": autoval[1] / autoval[0],
                 "autovalores_estandarizado": autoval_est, "tipo": tipo},
    "en_R": en_R,
    "doc_cercano_critico": {"doc": df.Documento[i_cr], "dist_estandarizada": dist_cr, "x": x[i_cr], "y": y[i_cr], "z": z[i_cr],
                            "f_en_nota": f_modelo(beta, x[i_cr], y[i_cr]), "fuente": meta.Fuente[i_cr], "enfoque": meta.Enfoque[i_cr],
                            "dx_abs": abs(x[i_cr] - xs), "dy_abs": abs(y[i_cr] - ys)},
    "doc_cercano_crudo": df.Documento[i_cr_crudo],
    "dist_media_centroide": np.hypot((x - mx) / sx, (y - my) / sy).mean(),
    "restriccion": {"pendiente": pend, "grad_g_x": gx_, "grad_g_y": gy_, "g_en_critico": c_star,
                    "x_ini_R": x_ini, "x_fin_R": x_fin,
                    "rhs_g": mx / sx + my / sy,
                    "docs_cerca_recta": [df.Documento[i] for i in range(30) if abs(g_rest(x[i], y[i])) < 0.25]},
    "lagrange": {"x_R": xR, "y_R": yR, "lambda": lam, "f_R": fR, "u_R": u_R, "v_R": v_R,
                 "grad_f": grad_R, "d_dir": d_dir, "dHd": dHd, "phi_segunda": phi2,
                 "dfdc_numerica": dfdc, "doc_cercano": df.Documento[i_R], "dist_doc_cercano": dist_R,
                 "en_R": bool(xmin < xR < xmax and ymin < yR < ymax)},
    "ajuste": {"rmse": rmse, "r2": r2, "sigma_z": z.std()},
    "comparacion": {"diferencia_f": dif_f, "diferencia_relativa_pct": 100 * dif_f / fs,
                    "diferencia_vs_amplitud_z_pct": 100 * dif_f / (z.max() - z.min()),
                    "dx_abs": abs(xR - xs), "dy_abs": abs(yR - ys), "dist_estandarizada": dist_est},
})
print("Resultados guardados en resultados/bloque7.json")
