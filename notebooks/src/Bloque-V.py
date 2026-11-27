# %% [markdown]
# # Bloque V: derivadas parciales, gradiente, derivada direccional, diferencial y plano tangente
# Cada documento $D_i$ es un punto $(x_i, y_i, z_i)$ con
# $x$ = longitud media de oración (palabras/oración), $y$ = frecuencia relativa de los 12 términos de encuadre
# y $z$ = diversidad léxica. Del Bloque III se toma el modelo cuadrático por mínimos cuadrados
# $$f(x,y) = a + bx + cy + dx^2 + exy + gy^2 .$$
# **Advertencia de escala.** $x$ está en decenas y $y$ en centésimas, así que las derivadas respecto de $y$
# serán varios órdenes de magnitud mayores que las derivadas respecto de $x$. Eso no es un error: es el efecto
# de las unidades, y se tendrá en cuenta al graficar y al interpretar.

# %%
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from IPython.display import display
from comun import (cargar, etiquetas, caracteristicas, ajustar_modelo, f_modelo,
                   guardar_fig, guardar_resultados, COLOR_LADO)

df, meta, carac, terminos = cargar()
etq = etiquetas(meta)
x, y, z = caracteristicas()
beta = ajustar_modelo()
a, b, c, d, e, g = beta

# Región de estudio R = [x_min, x_max] × [y_min, y_max] (rango de los datos)
x_min, x_max, y_min, y_max = x.min(), x.max(), y.min(), y.max()
Lx, Ly = x_max - x_min, y_max - y_min
print("Coeficientes (a, b, c, d, e, g):", beta)
print(f"R = [{x_min:.4f}, {x_max:.4f}] × [{y_min:.6f}, {y_max:.6f}]   (Lx = {Lx:.4f}, Ly = {Ly:.6f})")

# %% [markdown]
# ## Problema 1: derivadas parciales de primer y segundo orden
# Con $f = a + bx + cy + dx^2 + exy + gy^2$:
# $$f_x = b + 2dx + ey,\qquad f_y = c + ex + 2gy,$$
# $$f_{xx} = 2d,\qquad f_{xy} = f_{yx} = e,\qquad f_{yy} = 2g .$$
# Se verifica con SymPy (forma simbólica y con los coeficientes numéricos del ajuste).

# %%
A_, B_, C_, D_, E_, G_ = sp.symbols("a b c d e g")
X, Y = sp.symbols("x y")
f_s = A_ + B_ * X + C_ * Y + D_ * X**2 + E_ * X * Y + G_ * Y**2

fx_s, fy_s = sp.diff(f_s, X), sp.diff(f_s, Y)
fxx_s, fxy_s = sp.diff(fx_s, X), sp.diff(fx_s, Y)
fyx_s, fyy_s = sp.diff(fy_s, X), sp.diff(fy_s, Y)

print("Formas simbólicas")
for nombre, expr in [("f_x", fx_s), ("f_y", fy_s), ("f_xx", fxx_s), ("f_xy", fxy_s), ("f_yx", fyx_s), ("f_yy", fyy_s)]:
    display(sp.Eq(sp.Symbol(nombre), expr))
assert sp.simplify(fxy_s - fyx_s) == 0   # igualdad de las parciales mixtas (Clairaut)

# Con los coeficientes numéricos del ajuste
coef = dict(zip((A_, B_, C_, D_, E_, G_), [float(v) for v in beta]))
f_n = f_s.subs(coef)
fx_n, fy_n = sp.expand(fx_s.subs(coef)), sp.expand(fy_s.subs(coef))
fxx_n, fxy_n, fyy_n = [float(s.subs(coef)) for s in (fxx_s, fxy_s, fyy_s)]
print("\nCon los coeficientes numéricos")
print("f_x(x,y) =", sp.N(fx_n, 6))
print("f_y(x,y) =", sp.N(fy_n, 6))
print(f"f_xx = {fxx_n:.6e},  f_xy = f_yx = {fxy_n:.6f},  f_yy = {fyy_n:.6f}")

# Funciones numéricas
fx = sp.lambdify((X, Y), fx_n, "numpy")
fy = sp.lambdify((X, Y), fy_n, "numpy")
f = lambda xx, yy: f_modelo(beta, xx, yy)

# Comprobación con diferencias finitas centrales en un punto cualquiera
xp, yp, hx, hy = 20.0, 0.015, 1e-4, 1e-7
assert abs((f(xp + hx, yp) - f(xp - hx, yp)) / (2 * hx) - fx(xp, yp)) < 1e-8
assert abs((f(xp, yp + hy) - f(xp, yp - hy)) / (2 * hy) - fy(xp, yp)) < 1e-6

# Matriz hessiana (constante, porque f es cuadrática) y punto crítico
H = np.array([[fxx_n, fxy_n], [fxy_n, fyy_n]])
autovalores = np.linalg.eigvalsh(H)
det_H = np.linalg.det(H)
crit = np.linalg.solve(H, -np.array([b, c]))     # ∇f = 0  ⇔  H·(x,y)ᵀ = −(b, c)ᵀ
sol_sym = sp.solve([fx_n, fy_n], [X, Y])
assert np.allclose([float(sol_sym[X]), float(sol_sym[Y])], crit)
print(f"\nHessiano: det = {det_H:.6f}, autovalores = {autovalores}")
print(f"Punto crítico (x*, y*) = ({crit[0]:.6f}, {crit[1]:.6f}),  f(x*, y*) = {f(*crit):.6f}")
print("Dentro de R:", x_min <= crit[0] <= x_max and y_min <= crit[1] <= y_max)

# %% [markdown]
# ## Problema 2: el gradiente y su campo vectorial
# $$\nabla f(x,y) = (f_x, f_y) = \big(b + 2dx + ey,\; c + ex + 2gy\big).$$
# Como $x$ y $y$ tienen escalas tan distintas, un `quiver` directo en datos sería ilegible
# ($f_y$ domina por varios órdenes de magnitud y todas las flechas saldrían verticales). Se hace lo siguiente:
# 1. El dibujo usa ejes cuadrados y la **dirección** de cada flecha es la de $\nabla f$ en las coordenadas reescaladas
#    $(x/L_x,\, y/L_y)$ del dibujo, es decir, el vector $(f_x L_x,\, f_y L_y)$. Así cada flecha es *perpendicular a las curvas de nivel
#    tal como se ven* en la figura.
# 2. Todas las flechas tienen la **misma longitud**; la información de magnitud va en el **color**, que es la
#    norma real $\lVert\nabla f\rVert = \sqrt{f_x^2 + f_y^2}$ en las unidades originales.

# %%
nx_, ny_ = 22, 16
xs, ys = np.linspace(x_min, x_max, nx_), np.linspace(y_min, y_max, ny_)
XX, YY = np.meshgrid(xs, ys)
FX, FY = fx(XX, YY), fy(XX, YY)
NORMA = np.hypot(FX, FY)
U, V = FX * Lx, FY * Ly                      # gradiente en coordenadas reescaladas del dibujo
U, V = U / np.hypot(U, V), V / np.hypot(U, V)  # flechas de longitud unitaria

xf, yf = np.linspace(x_min, x_max, 220), np.linspace(y_min, y_max, 220)
XF, YF = np.meshgrid(xf, yf)
ZF = f(XF, YF)

# Observación (x0, y0): documento más cercano al centroide en coordenadas estandarizadas
mx, my, sx, sy = x.mean(), y.mean(), x.std(), y.std()          # desviación poblacional (ddof = 0)
u_std, v_std = (x - mx) / sx, (y - my) / sy
dist_cent = np.hypot(u_std, v_std)
i0 = int(np.argmin(dist_cent))
doc0 = str(meta["Documento"][i0])
x0, y0, z0 = x[i0], y[i0], z[i0]

fig, ax = plt.subplots(figsize=(8.6, 7.2))
cs = ax.contour(XF, YF, ZF, levels=14, colors="0.6", linewidths=0.7)
ax.clabel(cs, fontsize=6.5, fmt="%.2f")
q = ax.quiver(XX, YY, U, V, NORMA, angles="uv", pivot="mid", cmap="viridis", width=0.004, scale=34)
cb = fig.colorbar(q, ax=ax, fraction=0.046, pad=0.03)
cb.set_label(r"$\|\nabla f\|$ (unidades originales)")
for lado, col in COLOR_LADO.items():
    m = (meta["Enfoque"] == lado).to_numpy()
    ax.scatter(x[m], y[m], s=16, color=col, alpha=0.65, edgecolor="white", linewidth=0.4, zorder=3, label=f"Datos: notas sobre {lado}")
ax.scatter(*crit, marker="*", s=230, color="gold", edgecolor="k", zorder=5, label=r"Punto crítico $(x^*, y^*)$")
ax.scatter(x0, y0, marker="D", s=70, color="tab:red", edgecolor="k", zorder=5, label=rf"Observación $(x_0, y_0)$ = {doc0}")
ax.set_xlim(x_min - 0.04 * Lx, x_max + 0.04 * Lx)
ax.set_ylim(y_min - 0.04 * Ly, y_max + 0.04 * Ly)
ax.set_box_aspect(1)
ax.set_xlabel(r"$x$: longitud media de oración (palabras/oración)")
ax.set_ylabel(r"$y$: frecuencia relativa de términos de encuadre")
ax.set_title(r"Campo del gradiente $\nabla f$ sobre $R$ (flechas unitarias; color = $\|\nabla f\|$)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8, framealpha=0.9)
guardar_fig("b5_campo_gradiente")
plt.show()
print(f"‖∇f‖ sobre la malla: mín = {NORMA.min():.4f}, máx = {NORMA.max():.4f}")

# %% [markdown]
# ## Problema 3: observación $(x_0, y_0)$ y valor de $\nabla f(x_0, y_0)$
# Se estandarizan las variables, $u_i = (x_i-\mu_x)/\sigma_x$ y $v_i = (y_i-\mu_y)/\sigma_y$ (desviación poblacional),
# y se elige el documento cuyo punto $(u_i, v_i)$ está más cerca del centroide $(0,0)$. Se estandariza *antes* de medir
# distancias para que $x$ y $y$ pesen lo mismo; en coordenadas crudas, la distancia solo dependería de $x$.

# %%
orden = np.argsort(dist_cent)[:5]
tabla = pd.DataFrame({
    "Documento": meta["Documento"].to_numpy()[orden], "x": x[orden], "y": y[orden], "z": z[orden],
    "u (estand.)": u_std[orden], "v (estand.)": v_std[orden], "Dist. al centroide": dist_cent[orden],
}).round(5)
display(tabla)

fx0, fy0 = float(fx(x0, y0)), float(fy(x0, y0))
f0 = float(f(x0, y0))
norma0 = float(np.hypot(fx0, fy0))
print(f"Observación elegida: {doc0}  (x0, y0) = ({x0:.6f}, {y0:.6f}),  z observado = {z0:.6f}")
print(f"Medias y desv. pobl.: μx = {mx:.6f}, μy = {my:.6f}, σx = {sx:.6f}, σy = {sy:.6f}")
print(f"f(x0, y0) = {f0:.6f}   (residuo z - f = {z0 - f0:.6f})")
print(f"∇f(x0, y0) = ({fx0:.6f}, {fy0:.6f}),  ‖∇f‖ = {norma0:.6f}")
# Efecto de moverse una desviación estándar (comparable entre variables)
sx_fx, sy_fy = sx * fx0, sy * fy0
print(f"σx·f_x = {sx_fx:.6f}   σy·f_y = {sy_fy:.6f}   (cambio de f al mover 1 desviación estándar)")
print(f"f_y·0.001 = {fy0 * 0.001:.6f}  (cambio de f si y sube 0.001, es decir 0.1 puntos porcentuales)")

# %% [markdown]
# **Interpretación.** $f_x(x_0,y_0)$ se mide en (diversidad léxica)/(palabra por oración): es el cambio de $z$ por cada palabra
# adicional por oración, con $y$ fija. $f_y(x_0,y_0)$ se mide en (diversidad léxica)/(unidad de frecuencia relativa):
# como $y$ vive en $[0.003,\,0.032]$, una unidad es 100 veces el rango observado, por lo que conviene leerlo por cada $0.001$ de $y$.
# Los signos indican que, en esta nota, alargar las oraciones aumenta ligeramente la diversidad léxica prevista y que
# aumentar la densidad de términos de encuadre la disminuye (los términos se repiten). La comparación justa entre variables es
# $\sigma_x f_x$ y $\sigma_y f_y$ (cambio por una desviación estándar), que se calcula arriba.

# %% [markdown]
# ## Problema 4: derivada direccional
# Para $\mathbf u$ unitario, $D_{\mathbf u} f(x_0,y_0) = \nabla f(x_0,y_0)\cdot \mathbf u$. Se calculan dos direcciones:
#
# * $\mathbf u_1 = \tfrac{1}{\sqrt2}(1,1)$: "una unidad de $x$ por cada unidad de $y$". Es unitaria, pero en datos mezcla escalas incomparables
#   (subir $y$ en 1 equivale a ir de 1.5 % a 101 % de densidad), así que describe la tasa **instantánea** y no un movimiento realista.
# * $\mathbf u_2 = (\sigma_x, \sigma_y)/\lVert(\sigma_x,\sigma_y)\rVert$: se avanza lo mismo **en desviaciones estándar** en cada variable
#   ($\Delta u = \Delta v$ en las coordenadas estandarizadas). Es la dirección "(1,1)" con sentido estadístico.

# %%
grad0 = np.array([fx0, fy0])
u1 = np.array([1.0, 1.0]) / np.sqrt(2)
u2 = np.array([sx, sy]) / np.hypot(sx, sy)
Du1, Du2 = float(grad0 @ u1), float(grad0 @ u2)

# Comprobación numérica con el cociente incremental (f es suave): [f(P + h u) - f(P)] / h
def Du_num(u, h=1e-6):
    return (f(x0 + h * u[0], y0 + h * u[1]) - f(x0 - h * u[0], y0 - h * u[1])) / (2 * h)

assert abs(Du_num(u1) - Du1) < 1e-6 and abs(Du_num(u2, 1e-5) - Du2) < 1e-6
print(f"u1 = ({u1[0]:.6f}, {u1[1]:.6f})   D_u1 f(x0,y0) = {Du1:.6f}")
print(f"u2 = ({u2[0]:.6f}, {u2[1]:.6f})   D_u2 f(x0,y0) = {Du2:.6f}")
print(f"Valores extremos de D_u f: máx = ‖∇f‖ = {norma0:.6f} (u = ∇f/‖∇f‖), mín = {-norma0:.6f}")
u_asc = grad0 / norma0
print(f"Dirección de máximo crecimiento u = ({u_asc[0]:.6f}, {u_asc[1]:.6f}); ángulo con ∇f: 0")
print(f"cos(ángulo entre u2 y ∇f) = {Du2 / norma0:.6f}")

# %% [markdown]
# **Comentario.** $D_{\mathbf u_1}f$ es grande y negativa porque $\mathbf u_1$ apunta mitad hacia $y$ y $f_y$ es enorme en unidades crudas.
# $D_{\mathbf u_2}f$ es mucho menor y de signo opuesto: $\mathbf u_2$ es casi horizontal ($\sigma_y\ll\sigma_x$), así que casi solo cuenta $f_x$.
# La *misma* función tiene tasas de cambio de órdenes de magnitud distintos según se mida el paso, por eso hay que decir siempre
# en qué unidades y en qué dirección se mueve uno. Ambas satisfacen $|D_{\mathbf u}f|\le\lVert\nabla f\rVert$ (desigualdad de Cauchy–Schwarz).

# %% [markdown]
# ## Problema 5: dirección con derivada direccional cero
# $D_{\mathbf u}f = \nabla f\cdot\mathbf u = 0 \iff \mathbf u\perp\nabla f$. En $\mathbb R^2$, los vectores unitarios ortogonales a
# $(f_x, f_y)$ son $\pm(-f_y,\, f_x)/\lVert\nabla f\rVert$. Como $\nabla f$ es normal a la curva de nivel $f = f(x_0,y_0)$,
# esa dirección es **tangente a la curva de nivel**: sobre ella $f$ no cambia a primer orden.
# La pendiente de la recta tangente es $dy/dx = -f_x/f_y$.

# %%
u_perp = np.array([-fy0, fx0]) / norma0
if u_perp[0] < 0:
    u_perp = -u_perp
pendiente = -fx0 / fy0
Du_perp = float(grad0 @ u_perp)
print(f"u_perp = ({u_perp[0]:.6f}, {u_perp[1]:.6f}),  ‖u_perp‖ = {np.linalg.norm(u_perp):.6f}")
print(f"∇f · u_perp = {Du_perp:.3e}")
print(f"Pendiente dy/dx de la tangente a la curva de nivel = {pendiente:.6f}  (y sube {pendiente:.5f} por cada palabra/oración más)")

# f casi no cambia al moverse sobre la tangente (error de segundo orden en h), pero sí sobre ∇f
for h in (1.0, 0.1, 0.01):
    print(f"h = {h:5}:  f(P + h u_perp) - f(P) = {f(x0 + h*u_perp[0], y0 + h*u_perp[1]) - f0: .3e}"
          f"   |   f(P + h·0.01·u_asc) - f(P) = {f(x0 + 0.01*h*u_asc[0], y0 + 0.01*h*u_asc[1]) - f0: .3e}")

# En coordenadas estandarizadas el gradiente es (σx f_x, σy f_y) y su ortogonal da la MISMA dirección geométrica
grad_est = np.array([sx_fx, sy_fy])
perp_est = np.array([-grad_est[1], grad_est[0]])
dir_datos = np.array([sx * perp_est[0], sy * perp_est[1]]); dir_datos /= np.linalg.norm(dir_datos)
if dir_datos[0] < 0:
    dir_datos = -dir_datos
assert np.allclose(dir_datos, u_perp)
print("La ortogonal del gradiente estandarizado, devuelta a datos, coincide con u_perp:", dir_datos)

# Figura: curva de nivel por (x0, y0), ∇f y la tangente
wx, wy = 14.0, 0.014    # ventana alrededor de la observación
xw, yw = np.linspace(x0 - wx / 2, x0 + wx / 2, 250), np.linspace(y0 - wy / 2, y0 + wy / 2, 250)
XW, YW = np.meshgrid(xw, yw)
fig, ax = plt.subplots(figsize=(7.4, 7.0))
ax.contour(XW, YW, f(XW, YW), levels=18, colors="0.78", linewidths=0.6)
ax.contour(XW, YW, f(XW, YW), levels=[f0], colors="tab:blue", linewidths=2.0)
gh = np.array([fx0 * wx, fy0 * wy]); gh /= np.linalg.norm(gh)    # ∇f en las coordenadas reescaladas del dibujo
s = 0.33
def flecha(dirv, col, txt, off):
    ax.annotate("", xy=(x0 + s * wx * dirv[0], y0 + s * wy * dirv[1]), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, shrinkA=0, shrinkB=0))
    ax.text(x0 + s * wx * dirv[0] + off[0] * wx, y0 + s * wy * dirv[1] + off[1] * wy, txt, color=col, fontsize=10, ha="center")
flecha(gh, "tab:red", r"$\nabla f(x_0,y_0)$", (0.0, 0.025))
flecha(np.array([-gh[1], gh[0]]), "tab:green", r"$\mathbf{u}_\perp$ (tangente)", (0.02, 0.03))
flecha(np.array([gh[1], -gh[0]]), "tab:green", r"$-\mathbf{u}_\perp$", (0.0, -0.045))
ax.scatter(x0, y0, s=60, color="k", zorder=6)
ax.text(x0 - 0.03 * wx, y0 - 0.045 * wy, rf"$(x_0,y_0)$ = {doc0}", fontsize=9, ha="right")
ax.legend(handles=[Line2D([0], [0], color="tab:blue", lw=2, label=rf"Curva de nivel $f = {f0:.4f}$")], loc="lower right", fontsize=8)
ax.set_box_aspect(1)
ax.set_xlabel(r"$x$: longitud media de oración (palabras/oración)")
ax.set_ylabel(r"$y$: frecuencia relativa de términos de encuadre")
ax.set_title(r"$\nabla f \perp$ curva de nivel; $\mathbf{u}_\perp$ es tangente (dibujo en ejes reescalados)")
guardar_fig("b5_ortogonalidad")
plt.show()

# %% [markdown]
# ## Problema 6: diferencial $df = f_x\,dx + f_y\,dy$
# Se toma $dx = 0.5$ palabras/oración y $dy = 0.001$ (0.1 puntos porcentuales de densidad de términos de encuadre).
# Como $f$ es cuadrática, el desarrollo de Taylor es **exacto**:
# $$\Delta f = df + \tfrac12\left(f_{xx}\,dx^2 + 2 f_{xy}\,dx\,dy + f_{yy}\,dy^2\right),$$
# así que el error del diferencial es exactamente el término cuadrático de la derecha.

# %%
dx, dy = 0.5, 0.001
df_dif = fx0 * dx + fy0 * dy
Df = float(f(x0 + dx, y0 + dy) - f0)
err_abs = abs(Df - df_dif)
err_rel = err_abs / abs(Df)
resto_2 = 0.5 * (fxx_n * dx**2 + 2 * fxy_n * dx * dy + fyy_n * dy**2)
assert np.isclose(Df - df_dif, resto_2)    # identidad exacta para cuadráticas
print(f"f_x dx = {fx0*dx:.6f},  f_y dy = {fy0*dy:.6f}")
print(f"df = {df_dif:.6f}")
print(f"Δf = f(x0+dx, y0+dy) - f(x0, y0) = {Df:.6f}")
print(f"error absoluto = {err_abs:.6f},  error relativo = {err_rel:.2%}")
print(f"término cuadrático ½[f_xx dx² + 2 f_xy dx dy + f_yy dy²] = {resto_2:.6f}")
print(f"  de ellos: f_xx dx²/2 = {0.5*fxx_n*dx**2:.2e},  f_xy dx dy = {fxy_n*dx*dy:.2e},  f_yy dy²/2 = {0.5*fyy_n*dy**2:.2e}")

# Cómo mejora la aproximación al reducir el paso: (dx, dy) = t·(0.5, 0.001)
filas = []
for t in (1, 0.5, 0.25, 0.1, 0.01):
    ddx, ddy = t * dx, t * dy
    dfi = fx0 * ddx + fy0 * ddy
    Dfi = float(f(x0 + ddx, y0 + ddy) - f0)
    filas.append({"t": t, "dx": ddx, "dy": ddy, "df": dfi, "Δf": Dfi, "|Δf - df|": abs(Dfi - dfi), "error relativo": abs(Dfi - dfi) / abs(Dfi)})
tabla_t = pd.DataFrame(filas)
display(tabla_t)

# %% [markdown]
# **Comentario.** Con $dx=0.5$ y $dy=0.001$ la aproximación lineal es *mala* (error relativo cercano a 45 %), y no es por un descuido: en $y$ la
# curvatura es enorme ($f_{yy}=2g\approx 472$) frente a una pendiente moderada ($f_y\approx -0.62$), y además los dos sumandos de $df$ tienen signo opuesto
# y se cancelan parcialmente, lo que agranda el error *relativo*. El término cuadrático $\tfrac12 f_{yy}\,dy^2$ domina el error.
# La tabla confirma que el error es de orden $\lVert(dx,dy)\rVert^2$: al reducir el paso a la mitad, el error absoluto se reduce a la cuarta parte, y el error relativo cae casi en proporción a $t$ (alrededor de $0.8\,t$ para $t$ pequeño), de modo que con $t=0.01$ ya es menor de 1 %.

# %% [markdown]
# ## Problema 7: plano tangente en $(x_0, y_0, f(x_0,y_0))$
# $$z = f(x_0,y_0) + f_x(x_0,y_0)(x-x_0) + f_y(x_0,y_0)(y-y_0),$$
# con vector normal $\mathbf n = (f_x, f_y, -1)$. Como el hessiano es definido positivo ($f$ convexa), la superficie queda
# **por encima** del plano: $f - T = \tfrac12\,\mathbf h^{\!\top} H\,\mathbf h \ge 0$.

# %%
def plano(xx, yy):
    return f0 + fx0 * (xx - x0) + fy0 * (yy - y0)

k0 = f0 - fx0 * x0 - fy0 * y0          # z = k0 + f_x x + f_y y
dif = f(XF, YF) - plano(XF, YF)
H_pos = bool(np.all(autovalores > 0))
print(f"f(x0, y0) = {f0:.6f}")
print(f"Plano: z = {f0:.6f} + ({fx0:.6f})(x - {x0:.6f}) + ({fy0:.6f})(y - {y0:.6f})")
print(f"Forma z = k0 + f_x x + f_y y con k0 = {k0:.6f}")
print(f"Normal n = ({fx0:.6f}, {fy0:.6f}, -1)")
print(f"Hessiano definido positivo: {H_pos};  mín de f - plano sobre R = {dif.min():.3e} (≥ 0)")
assert H_pos and dif.min() > -1e-12

# %%
fig = plt.figure(figsize=(13.5, 6.2))
paneles = [
    (x_min, x_max, y_min, y_max, "Sobre toda la región $R$", 55),
    (x0 - 4, x0 + 4, y0 - 0.004, y0 + 0.004, r"Vecindad de $(x_0,y_0)$ (ampliación)", 40),
]
for k, (xa, xb, ya, yb, titulo, n) in enumerate(paneles, 1):
    ax = fig.add_subplot(1, 2, k, projection="3d")
    XG, YG = np.meshgrid(np.linspace(xa, xb, n), np.linspace(ya, yb, n))
    ax.plot_surface(XG, YG, f(XG, YG), cmap="viridis", alpha=0.62, linewidth=0, antialiased=True)
    ax.plot_surface(XG, YG, plano(XG, YG), color="tab:red", alpha=0.45, linewidth=0)
    ax.scatter([x0], [y0], [f0], color="k", s=55, depthshade=False)
    ax.set_box_aspect((1, 1, 0.7))
    ax.set_xlabel("$x$ (palabras/oración)", labelpad=8)
    ax.set_ylabel("$y$ (frec. relativa)", labelpad=12)
    ax.set_zlabel("$z$ (diversidad léxica)", labelpad=6)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    ax.zaxis.set_major_formatter(plt.FormatStrFormatter("%.2f" if k == 1 else "%.3f"))
    ax.set_title(titulo)
    ax.view_init(elev=22, azim=-58)
fig.legend(handles=[Line2D([0], [0], color="tab:green", lw=6, alpha=0.7, label=r"Superficie $z=f(x,y)$"),
                    Line2D([0], [0], color="tab:red", lw=6, alpha=0.6, label="Plano tangente"),
                    Line2D([0], [0], marker="o", color="k", lw=0, label=rf"$(x_0,y_0,f(x_0,y_0))$ = {doc0}")],
           loc="lower center", ncol=3, fontsize=9)
fig.subplots_adjust(bottom=0.1, wspace=0.08)
guardar_fig("b5_plano_tangente")
plt.show()

# %%
guardar_resultados("bloque5", {
    "coeficientes": {"a": a, "b": b, "c": c, "d": d, "e": e, "g": g},
    "region_R": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max, "Lx": Lx, "Ly": Ly},
    "parciales_segundo_orden": {"fxx": fxx_n, "fxy": fxy_n, "fyx": fxy_n, "fyy": fyy_n},
    "hessiano": {"matriz": H, "det": det_H, "autovalores": autovalores},
    "punto_critico": {"x": crit[0], "y": crit[1], "f": f(*crit)},
    "norma_grad_malla": {"min": NORMA.min(), "max": NORMA.max()},
    "estandarizacion": {"mu_x": mx, "mu_y": my, "sigma_x": sx, "sigma_y": sy},
    "observacion": {
        "documento": doc0, "indice": i0, "x0": x0, "y0": y0, "z0": z0, "u": u_std[i0], "v": v_std[i0],
        "dist_centroide": dist_cent[i0], "f0": f0, "residuo": z0 - f0,
        "fx0": fx0, "fy0": fy0, "norma_grad": norma0,
        "sigma_x_fx": sx_fx, "sigma_y_fy": sy_fy, "fy0_por_0p001": fy0 * 0.001,
        "siguientes_cercanos": [{"documento": str(meta["Documento"][j]), "dist": dist_cent[j]} for j in np.argsort(dist_cent)[1:4]],
    },
    "derivada_direccional": {
        "u1": u1, "Du1": Du1, "u2": u2, "Du2": Du2, "cos_u2_grad": Du2 / norma0,
        "max": norma0, "min": -norma0,
    },
    "direccion_cero": {"u_perp": u_perp, "Du_perp": Du_perp, "pendiente": pendiente},
    "diferencial": {
        "dx": dx, "dy": dy, "fx_dx": fx0 * dx, "fy_dy": fy0 * dy, "df": df_dif, "Delta_f": Df,
        "error_abs": err_abs, "error_rel": err_rel, "resto_cuadratico": resto_2,
        "resto_fxx": 0.5 * fxx_n * dx**2, "resto_fxy": fxy_n * dx * dy, "resto_fyy": 0.5 * fyy_n * dy**2,
        "tabla_pasos": tabla_t.to_dict(orient="records"),
    },
    "plano_tangente": {"f0": f0, "fx0": fx0, "fy0": fy0, "k0": k0, "normal": [fx0, fy0, -1.0],
                       "min_f_menos_plano": dif.min()},
})
print("Resultados guardados en resultados/bloque5.json")
