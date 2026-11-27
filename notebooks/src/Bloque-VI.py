# %% [markdown]
# # Bloque VI: cambio de coordenadas (estandarización) y regla de la cadena
# Cada nota $D_i$ es un punto $(x_i, y_i, z_i)$ con $x$ = longitud promedio de oración, $y$ = frecuencia relativa de los 12 términos de encuadre
# y $z$ = diversidad léxica. El modelo cuadrático $f(x,y)=a+bx+cy+dx^2+exy+gy^2$ es el ajustado por mínimos cuadrados (Bloque III).
# En este bloque se cambia a coordenadas estandarizadas $(u,v)$ y se reescribe el modelo como $F=f\circ S$.

# %%
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt
from comun import (cargar, etiquetas, caracteristicas, ajustar_modelo, f_modelo,
                   guardar_fig, guardar_resultados, COLOR_LADO)

df, meta, carac, terminos = cargar()
etq = etiquetas(meta)
lado = meta["Enfoque"].to_numpy()
x, y, z = caracteristicas()
beta = ajustar_modelo()
a, b, c, d, e, g = beta
print("Modelo f(x,y) = a + b x + c y + d x² + e xy + g y²")
for nombre, val in zip("abcdeg", beta):
    print(f"  {nombre} = {val:.10g}")

# %% [markdown]
# ## Problema 1: medias, desviaciones estándar y la transformación $T$
# $$\mu_x=\frac1{30}\sum x_i,\quad \sigma_x=\sqrt{\frac1{30}\sum (x_i-\mu_x)^2},\qquad
# T(x,y)=\left(\frac{x-\mu_x}{\sigma_x},\ \frac{y-\mu_y}{\sigma_y}\right)=(u,v).$$
# Se usa la desviación estándar **poblacional** (`numpy.std` con `ddof=0`, dividiendo entre $n=30$), porque los 30 documentos son
# todo el conjunto que se analiza. Con `ddof=1` los resultados cambiarían ligeramente, pero la estructura del bloque sería la misma.
#
# La escala de $y$ es cientos de veces menor que la de $x$ (la frecuencia relativa está entre 0.003 y 0.032, mientras que la longitud de oración está entre 10.9 y 37.3 palabras; $\sigma_x/\sigma_y\approx 659$).
# Estandarizar pone ambas variables en unidades de "desviaciones estándar", de modo que $u$ y $v$ son comparables y los coeficientes del modelo dejan de diferir en órdenes de magnitud.

# %%
n = len(x)
mu_x, mu_y = x.mean(), y.mean()
sig_x, sig_y = x.std(ddof=0), y.std(ddof=0)
u = (x - mu_x) / sig_x
v = (y - mu_y) / sig_y

print(f"n = {n}")
print(f"mu_x    = {mu_x:.6f}    sigma_x = {sig_x:.6f}")
print(f"mu_y    = {mu_y:.6f}    sigma_y = {sig_y:.6f}")
print(f"rango x = [{x.min():.4f}, {x.max():.4f}]    rango y = [{y.min():.7f}, {y.max():.7f}]")
print(f"Tras estandarizar: media(u)={u.mean():.2e}, std(u)={u.std():.6f}, media(v)={v.mean():.2e}, std(v)={v.std():.6f}")
pd.DataFrame({"Documento": df["Documento"], "Enfoque": lado, "x": x, "y": y, "z": z, "u": u, "v": v}).round(5)

# %%
fig = plt.figure(figsize=(12.5, 5.6))
for k, (X_, Y_, tit, lx, ly) in enumerate([
        (x, y, "Antes de estandarizar: $(x_i, y_i, z_i)$", "x (palabras por oración)", "y (frec. relativa de términos)"),
        (u, v, "Después de estandarizar: $(u_i, v_i, z_i)$", "u (desv. estándar de x)", "v (desv. estándar de y)")]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    for l, col in COLOR_LADO.items():
        m = lado == l
        ax.scatter(X_[m], Y_[m], z[m], color=col, s=30, edgecolor="white", linewidth=0.4, depthshade=False,
                   label=f"Nota sobre {l}")
    ax.set_xlabel(lx, labelpad=8)
    ax.set_ylabel(ly, labelpad=10)
    ax.set_zlabel("z (diversidad léxica)", labelpad=6)
    ax.set_title(tit)
    ax.view_init(elev=22, azim=-58)
    if k == 0:
        ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
guardar_fig("b6_estandarizacion_3d")
plt.show()

# %% [markdown]
# La forma de la nube no cambia (solo hay traslación y escalamiento por eje), pero ahora $u$ y $v$ varían en un rango parecido, centrado en 0.
# Si se dibuja el plano $(x,y)$ con la misma escala en ambos ejes, se ve por qué conviene estandarizar: los puntos originales quedan aplastados en una franja,
# y los estandarizados forman una nube bien repartida.

# %%
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
for ax, (X_, Y_, tit, lx, ly) in zip(axs, [
        (x, y, "$(x_i, y_i)$ con escala igual en ambos ejes", "x", "y"),
        (u, v, "$(u_i, v_i)$ con escala igual en ambos ejes", "u", "v")]):
    for l, col in COLOR_LADO.items():
        m = lado == l
        ax.scatter(X_[m], Y_[m], color=col, s=28, edgecolor="white", linewidth=0.4, label=f"Nota sobre {l}")
    ax.set_xlabel(lx)
    ax.set_ylabel(ly)
    ax.set_title(tit)
    ax.grid(alpha=0.3)
axs[0].set_aspect("equal", adjustable="datalim")
axs[1].set_aspect("equal", adjustable="datalim")
axs[1].axhline(0, color="#777", lw=0.8)
axs[1].axvline(0, color="#777", lw=0.8)
axs[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
guardar_fig("b6_estandarizacion_2d")
plt.show()

# %% [markdown]
# ## Problema 2: matriz Jacobiana $J_T$
# $u=(x-\mu_x)/\sigma_x$ y $v=(y-\mu_y)/\sigma_y$, así que $u_x=1/\sigma_x$, $u_y=0$, $v_x=0$, $v_y=1/\sigma_y$.
# La matriz es diagonal y **constante** (no depende del punto), porque $T$ es afín.

# %%
xs, ys, mx_s, my_s, sx_s, sy_s = sp.symbols("x y mu_x mu_y sigma_x sigma_y", positive=True)
T_sim = sp.Matrix([(xs - mx_s) / sx_s, (ys - my_s) / sy_s])
JT_sim = T_sim.jacobian([xs, ys])
print("J_T simbólica:")
sp.pprint(JT_sim)

JT = np.diag([1 / sig_x, 1 / sig_y])
print("\nJ_T numérica:\n", JT)
det_JT = np.linalg.det(JT)
print(f"\ndet J_T = 1/(sigma_x sigma_y) = {det_JT:.6f}")

# Comprobación con diferencias finitas centrales en un punto cualquiera
def T_num(p):
    return np.array([(p[0] - mu_x) / sig_x, (p[1] - mu_y) / sig_y])

p0 = np.array([x[0], y[0]])
h = np.array([1e-4, 1e-7])
JT_fd = np.column_stack([(T_num(p0 + h[k] * np.eye(2)[k]) - T_num(p0 - h[k] * np.eye(2)[k])) / (2 * h[k]) for k in range(2)])
print("Máxima diferencia contra diferencias finitas:", np.abs(JT_fd - JT).max())

# %% [markdown]
# **Interpretación geométrica.** $T$ es la composición de dos pasos: (1) una *traslación* que lleva el centro de masa $(\mu_x,\mu_y)$ al origen y
# (2) un *reescalamiento independiente de cada eje* por $1/\sigma_x$ y $1/\sigma_y$. Como $J_T$ es diagonal, no hay rotación ni sesgo: los ejes
# se estiran o se comprimen, pero siguen siendo perpendiculares. El eje $y$ se estira mucho más (factor $1/\sigma_y\approx 124$) que el eje $x$ (factor $1/\sigma_x\approx 0.19$),
# lo cual compensa la diferencia de escala original. El determinante $\det J_T=1/(\sigma_x\sigma_y)$ es el factor por el que $T$ multiplica las áreas.

# %% [markdown]
# ## Problema 3: transformación inversa y $F(u,v)=f(\mu_x+\sigma_x u,\ \mu_y+\sigma_y v)$
# De $u=(x-\mu_x)/\sigma_x$ se obtiene $x=\mu_x+\sigma_x u$ (igual para $y$), es decir $S(u,v)=(\mu_x+\sigma_x u,\ \mu_y+\sigma_y v)$ con $J_S=\operatorname{diag}(\sigma_x,\sigma_y)=J_T^{-1}$.
# Se sustituye $S$ en $f$ y se expande con sympy. Los coeficientes de $f$, $\mu$ y $\sigma$ se pasan como racionales exactos (sin error de redondeo en el desarrollo).

# %%
us, vs = sp.symbols("u v", real=True)
R = sp.Rational  # los floats de numpy se convierten exactamente
a_s, b_s, c_s, d_s, e_s, g_s = [R(float(t)) for t in beta]
mx_r, my_r, sx_r, sy_r = [R(float(t)) for t in (mu_x, mu_y, sig_x, sig_y)]

f_sim = lambda X, Y: a_s + b_s * X + c_s * Y + d_s * X**2 + e_s * X * Y + g_s * Y**2
S_sim = sp.Matrix([mx_r + sx_r * us, my_r + sy_r * vs])
F_comp = f_sim(S_sim[0], S_sim[1])        # f(S(u, v)) sin expandir
F_exp = sp.expand(F_comp)
P = sp.Poly(F_exp, us, vs)
A_, B_, C_, D_, E_, G_ = [float(P.coeff_monomial(m)) for m in (1, us, vs, us**2, us * vs, vs**2)]
coef_F = np.array([A_, B_, C_, D_, E_, G_])


def poly_str(co, var=("u", "v"), dec=6):
    nombres = ["", f"{var[0]}", f"{var[1]}", f"{var[0]}²", f"{var[0]}{var[1]}", f"{var[1]}²"]
    s = f"{co[0]:.{dec}f}"
    for cf, nm in zip(co[1:], nombres[1:]):
        s += f" {'+' if cf >= 0 else '−'} {abs(cf):.{dec}f}·{nm}"
    return s


print("F(u,v) =", poly_str(coef_F))
print("S(u,v) = (%.6f + %.6f u,  %.7f + %.7f v)" % (mu_x, sig_x, mu_y, sig_y))

# Fórmulas analíticas de los coeficientes
fx_mu = b + 2 * d * mu_x + e * mu_y
fy_mu = c + e * mu_x + 2 * g * mu_y
coef_ana = np.array([f_modelo(beta, mu_x, mu_y), sig_x * fx_mu, sig_y * fy_mu, d * sig_x**2, e * sig_x * sig_y, g * sig_y**2])
print("\nCoeficientes (sympy)   :", coef_F)
print("Coeficientes (fórmulas):", coef_ana)
print("Diferencia máxima      :", np.abs(coef_F - coef_ana).max())

tabla_coef = pd.DataFrame({"f(x,y)": beta, "F(u,v)": coef_F},
                          index=["a  ↔  A", "b  ↔  B", "c  ↔  C", "d  ↔  D", "e  ↔  E", "g  ↔  G"])
print("\nOrden de magnitud de los coeficientes: |c|/|b| = %.0f en f, |C|/|B| = %.2f en F" % (abs(c / b), abs(C_ / B_)))
tabla_coef

# %% [markdown]
# Los coeficientes de $F$ tienen una expresión cerrada:
# $A=f(\mu_x,\mu_y)$, $B=\sigma_x f_x(\mu_x,\mu_y)$, $C=\sigma_y f_y(\mu_x,\mu_y)$, $D=\sigma_x^2 d$, $E=\sigma_x\sigma_y e$, $G=\sigma_y^2 g$.
# (Es la serie de Taylor de $f$ en $(\mu_x,\mu_y)$ escrita con la escala de las desviaciones estándar.) La comprobación numérica de arriba coincide con sympy.
# Además, mientras que en $f$ los coeficientes de $x$ y $y$ difieren por un factor de más de mil, en $F$ los coeficientes $B$ y $C$ son del mismo orden.

# %% [markdown]
# ## Problema 4: verificación de la regla de la cadena
# Se elige el documento cuya observación estandarizada $(u_i,v_i)$ está más cerca de $(0,0)$ (distancia euclidiana). Es el mismo criterio que usa el Bloque V,
# de modo que el punto sea el más "típico" del conjunto y quede bien dentro de la región de datos.

# %%
dist0 = np.hypot(u, v)
i = int(dist0.argmin())
doc = df["Documento"][i]
x_i, y_i, z_i, u_i, v_i = x[i], y[i], z[i], u[i], v[i]
orden = np.argsort(dist0)[:4]
print("Los 4 documentos más cercanos a (0,0):", [(df['Documento'][k], round(dist0[k], 4)) for k in orden])
print(f"\nDocumento elegido: {doc} ({meta['Fuente'][i]}, nota sobre {lado[i]})")
print(f"(x_i, y_i, z_i) = ({x_i:.6f}, {y_i:.8f}, {z_i:.6f})")
print(f"(u_i, v_i)      = ({u_i:.6f}, {v_i:.6f})   distancia a (0,0) = {dist0[i]:.6f}")
print("S(T(x_i,y_i)) - (x_i,y_i) =", (mu_x + sig_x * u_i) - x_i, (mu_y + sig_y * v_i) - y_i)

# %% [markdown]
# **Gradiente de $f$** en $(x_i,y_i)$: $\nabla f=(b+2dx+ey,\ c+ex+2gy)$.
# **Gradiente de $F$ directo**, derivando la forma expandida: $F_u=B+2Du+Ev$, $F_v=C+Eu+2Gv$.
# **Regla de la cadena**: $\nabla F(u_i,v_i)=J_S(u_i,v_i)^{T}\,\nabla f(x_i,y_i)$ con $J_S=\operatorname{diag}(\sigma_x,\sigma_y)$.

# %%
grad_f = np.array([b + 2 * d * x_i + e * y_i, c + e * x_i + 2 * g * y_i])
JS = np.diag([sig_x, sig_y])
cadena = JS.T @ grad_f

# (i) directo desde la forma expandida de F, derivada con sympy
Fu_sim, Fv_sim = sp.diff(F_exp, us), sp.diff(F_exp, vs)
print("F_u(u,v) =", sp.N(Fu_sim, 6))
print("F_v(u,v) =", sp.N(Fv_sim, 6))
grad_F_directo = np.array([float(Fu_sim.subs({us: u_i, vs: v_i})), float(Fv_sim.subs({us: u_i, vs: v_i}))])
# (ii) derivando f(S(u,v)) sin expandir (composición)
grad_F_comp = np.array([float(sp.diff(F_comp, us).subs({us: u_i, vs: v_i})), float(sp.diff(F_comp, vs).subs({us: u_i, vs: v_i}))])
# (iii) fórmulas con los coeficientes de F en punto flotante
grad_F_coef = np.array([B_ + 2 * D_ * u_i + E_ * v_i, C_ + E_ * u_i + 2 * G_ * v_i])
# (iv) diferencias finitas centrales de F
F_num = lambda uu, vv: A_ + B_ * uu + C_ * vv + D_ * uu**2 + E_ * uu * vv + G_ * vv**2
hh = 1e-5
grad_F_fd = np.array([(F_num(u_i + hh, v_i) - F_num(u_i - hh, v_i)) / (2 * hh),
                      (F_num(u_i, v_i + hh) - F_num(u_i, v_i - hh)) / (2 * hh)])

print(f"\nF(u_i,v_i) = {F_num(u_i, v_i):.12f}   f(x_i,y_i) = {f_modelo(beta, x_i, y_i):.12f}   z_i = {z_i:.6f}")
print(f"\n∇f(x_i,y_i)                  = {grad_f}")
print(f"J_S^T ∇f (regla de la cadena)  = {cadena}")
print(f"∇F directo (F expandida)       = {grad_F_directo}")
print(f"∇F desde f(S(u,v)) sin expandir = {grad_F_comp}")
print(f"∇F con coeficientes A..G       = {grad_F_coef}")
print(f"∇F diferencias finitas         = {grad_F_fd}")
dif_directo = np.abs(grad_F_directo - cadena)
dif_comp = np.abs(grad_F_comp - cadena)
dif_coef = np.abs(grad_F_coef - cadena)
dif_fd = np.abs(grad_F_fd - cadena)
print(f"\n|∇F directo - J_S^T ∇f|       = {dif_directo}   (máx {dif_directo.max():.2e})")
print(f"|∇F composición - J_S^T ∇f|   = {dif_comp}   (máx {dif_comp.max():.2e})")
print(f"|∇F coeficientes - J_S^T ∇f|   = {dif_coef}   (máx {dif_coef.max():.2e})")
print(f"|∇F dif. finitas - J_S^T ∇f|   = {dif_fd}   (máx {dif_fd.max():.2e})")
print("¿Coinciden? ", np.allclose(grad_F_directo, cadena, rtol=0, atol=1e-14))

# %% [markdown]
# Los gradientes coinciden hasta el error de redondeo de punto flotante (del orden de $10^{-17}$), así que la regla de la cadena se verifica.
# Observa que $\nabla f$ tiene componentes de órdenes muy distintos (la de $y$ es unas 300 veces mayor), mientras que en $\nabla F$ ambas están en la misma escala:
# $J_S^T$ multiplica la componente $x$ por $\sigma_x\approx 5.3$ y la componente $y$ por $\sigma_y\approx 0.008$.

# %% [markdown]
# ## Problema 5: parametrización de la superficie $\Phi(u,v)=(u,v,F(u,v))$
# La región de parámetros se toma como el rectángulo que contiene a los 30 documentos estandarizados:
# $[u_{\min},u_{\max}]\times[v_{\min},v_{\max}]$. Es exactamente la imagen por $T$ del rectángulo original $R=[x_{\min},x_{\max}]\times[y_{\min},y_{\max}]$ del Bloque III.

# %%
u_min, u_max, v_min, v_max = u.min(), u.max(), v.min(), v.max()
print(f"u ∈ [{u_min:.6f}, {u_max:.6f}]    v ∈ [{v_min:.6f}, {v_max:.6f}]")
print("Φ(u,v) = (u, v, %s)" % poly_str(coef_F))
print("Comprobación S(esquinas) = rectángulo original:",
      (mu_x + sig_x * u_min, mu_x + sig_x * u_max), (mu_y + sig_y * v_min, mu_y + sig_y * v_max))

gu, gv = np.linspace(u_min, u_max, 70), np.linspace(v_min, v_max, 70)
UU, VV = np.meshgrid(gu, gv)
FF = F_num(UU, VV)
print(f"F sobre la región: mín = {FF.min():.4f}, máx = {FF.max():.4f}   |  z observado: [{z.min():.4f}, {z.max():.4f}]")
F_en_datos = F_num(u, v)
print(f"F evaluada en los 30 documentos coincide con f(x_i,y_i): {np.allclose(F_en_datos, f_modelo(beta, x, y))}")

# %%
fig = plt.figure(figsize=(9.5, 7))
ax = fig.add_subplot(projection="3d")
sup = ax.plot_surface(UU, VV, FF, cmap="viridis", alpha=0.62, linewidth=0, antialiased=True, rstride=1, cstride=1)
for l, col in COLOR_LADO.items():
    m = (lado == l) & (np.arange(n) != i)
    ax.scatter(u[m], v[m], z[m], color=col, s=34, edgecolor="white", linewidth=0.5, depthshade=False,
               label=f"Nota sobre {l} $(u_k,v_k,z_k)$")
ax.scatter([u_i], [v_i], [z_i], color="black", marker="*", s=190, edgecolor="white", linewidth=0.6, depthshade=False,
           label=f"{doc} (punto elegido)")
ax.set_xlabel("u", labelpad=8)
ax.set_ylabel("v", labelpad=8)
ax.set_zlabel("z = F(u, v)", labelpad=6)
ax.set_title(r"Superficie $\Phi(u,v)=(u,v,F(u,v))$ sobre $[u_{\min},u_{\max}]\times[v_{\min},v_{\max}]$")
ax.view_init(elev=24, azim=-122)
fig.colorbar(sup, ax=ax, shrink=0.55, pad=0.08, label="F(u, v)")
ax.legend(loc="upper left", fontsize=8)
guardar_fig("b6_superficie")
plt.show()

# %% [markdown]
# La superficie es la misma gráfica del modelo $z=f(x,y)$ del Bloque III, solo que en las coordenadas $(u,v)$: la forma no cambia, pero los ejes quedan en unidades comparables.
# Las esquinas del rectángulo quedan lejos de los datos (extrapolación), por eso el modelo solo es confiable cerca de la nube de puntos.

# %%
guardar_resultados("bloque6", {
    "beta_f": {k: val for k, val in zip("abcdeg", beta)},
    "n": n, "ddof": 0,
    "mu_x": mu_x, "mu_y": mu_y, "sigma_x": sig_x, "sigma_y": sig_y,
    "rango_x": [x.min(), x.max()], "rango_y": [y.min(), y.max()], "rango_z": [z.min(), z.max()],
    "u_media": u.mean(), "u_std": u.std(), "v_media": v.mean(), "v_std": v.std(),
    "JT": JT, "det_JT": det_JT, "dif_JT_dif_finitas": np.abs(JT_fd - JT).max(),
    "JS": JS, "factor_y_sobre_x": sig_x / sig_y,
    "S": {"mu_x": mu_x, "sigma_x": sig_x, "mu_y": mu_y, "sigma_y": sig_y},
    "F_coef": {k: val for k, val in zip("ABCDEG", coef_F)},
    "F_coef_formulas": {k: val for k, val in zip("ABCDEG", coef_ana)},
    "dif_coef_sympy_formulas": np.abs(coef_F - coef_ana).max(),
    "cociente_c_b": abs(c / b), "cociente_C_B": abs(C_ / B_),
    "doc_elegido": doc, "indice_doc": i, "fuente_doc": meta["Fuente"][i], "enfoque_doc": lado[i],
    "x_i": x_i, "y_i": y_i, "z_i": z_i, "u_i": u_i, "v_i": v_i, "dist_origen": dist0[i],
    "cercanos_origen": [(df["Documento"][k], dist0[k]) for k in orden],
    "F_ui_vi": F_num(u_i, v_i), "f_xi_yi": f_modelo(beta, x_i, y_i),
    "grad_f": grad_f, "grad_F_directo": grad_F_directo, "grad_F_cadena": cadena,
    "grad_F_composicion": grad_F_comp, "grad_F_coef": grad_F_coef, "grad_F_dif_finitas": grad_F_fd,
    "dif_directo": dif_directo, "dif_directo_max": dif_directo.max(),
    "dif_composicion_max": dif_comp.max(), "dif_coef_max": dif_coef.max(), "dif_fd_max": dif_fd.max(),
    "u_min": u_min, "u_max": u_max, "v_min": v_min, "v_max": v_max,
    "F_rango_region": [FF.min(), FF.max()],
})
