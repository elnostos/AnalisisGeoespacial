"""
01. Análisis de patrones de puntos (capítulo «Patrón de puntos» del libro guía).

Centrografía, densidad kernel, prueba de cuadrantes, funciones G, F, K y L de
Ripley, DBSCAN y función L no homogénea.

Ejecutar desde la carpeta del proyecto:  python Scripts/01_patrones_puntos.py
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")   # figuras a archivo, sin ventanas
import matplotlib.pyplot as plt
import seaborn as sbn
import shapely
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.patches import Ellipse
from scipy.spatial import cKDTree
from pointpats import centrography
from pointpats import distance_statistics, QStatistic
from sklearn.cluster import DBSCAN

from datos import cargar_panel, cargar_puntos, barrios_anio, salida, ANIOS, SEMILLA

panel = cargar_panel()
barrios = barrios_anio(panel, 2018)
db_todos = cargar_puntos()
resumen = {}

# ----------------------------------------------------------------------------
# 1. Centrografía (2018)
# ----------------------------------------------------------------------------
db = db_todos[db_todos["anio"] == 2018]
coordinates = db[["x", "y"]].values

mean_center = centrography.mean_center(db[["x", "y"]])
med_center = centrography.euclidean_median(db[["x", "y"]])
std_dist = centrography.std_distance(db[["x", "y"]])
major, minor, rotation = centrography.ellipse(db[["x", "y"]])

f, ax = plt.subplots(1, figsize=(9, 9))
barrios.plot(ax=ax, facecolor="none", edgecolor="grey", linewidth=0.3)
ax.scatter(db["x"], db["y"], s=0.75)
ax.scatter(*mean_center, color="red", marker="x", label="Centro medio")
ax.scatter(*med_center, color="limegreen", marker="o", label="Centro mediano")
ellipse = Ellipse(xy=mean_center, width=major * 2, height=minor * 2,
                  angle=np.rad2deg(rotation), facecolor="none",
                  edgecolor="red", linestyle="--", label="Elipse estándar")
ax.add_patch(ellipse)
ax.legend()
ax.set_axis_off()
plt.savefig(salida("01_puntos", "centrografia-2018.png"), dpi=200, bbox_inches="tight")
plt.close()

resumen["distancia_estandar_m"] = std_dist
resumen["elipse_semiejes_m"] = (major, minor)

# ----------------------------------------------------------------------------
# 2. Densidad kernel por año
# ----------------------------------------------------------------------------
f, axes = plt.subplots(1, 3, figsize=(18, 7))
for ax, anio in zip(axes, ANIOS):
    db_a = db_todos[db_todos["anio"] == anio]
    sbn.kdeplot(x=db_a["x"], y=db_a["y"], levels=25, fill=True, alpha=0.55,
                cmap="viridis_r", ax=ax)
    barrios.boundary.plot(ax=ax, color="#3a3a3a", linewidth=0.45)   # límites encima de la densidad
    ax.set_title(f"{anio} (n = {len(db_a)})")
    ax.set_aspect("equal")
    ax.set_axis_off()
plt.savefig(salida("01_puntos", "kde-anios.png"), dpi=200, bbox_inches="tight")
plt.close()

# ----------------------------------------------------------------------------
# 3. Prueba de cuadrantes por año
# ----------------------------------------------------------------------------
for anio in ANIOS:
    xy = db_todos.loc[db_todos["anio"] == anio, ["x", "y"]].values
    qstat = QStatistic(xy, nx=4, ny=4)
    resumen[f"cuadrantes_{anio}"] = (qstat.chi2, qstat.chi2_pvalue)

qstat = QStatistic(coordinates, nx=4, ny=4)
qstat.plot()
plt.savefig(salida("01_puntos", "cuadrantes-2018.png"), dpi=200, bbox_inches="tight")
plt.close()

# ----------------------------------------------------------------------------
# 4. Funciones G, F, K y L de Ripley (2018, 99 simulaciones)
# ----------------------------------------------------------------------------
g_test = distance_statistics.g_test(coordinates, support=40, keep_simulations=True, n_simulations=99)
f_test = distance_statistics.f_test(coordinates, support=40, keep_simulations=True, n_simulations=99)
k_test = distance_statistics.k_test(coordinates, support=40, keep_simulations=True, n_simulations=99)
l_test = distance_statistics.l_test(coordinates, support=40, keep_simulations=True, n_simulations=99)

f, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (test, nombre) in zip(axes.flat, [(g_test, "G"), (f_test, "F"), (k_test, "K"), (l_test, "L")]):
    # todas las simulaciones con líneas muy finas
    ax.plot(test.support, test.simulations.T, color="k", alpha=.01)
    # y la mediana de las simulaciones
    ax.plot(test.support, np.median(test.simulations, axis=0), color="cyan", label="Mediana de las simulaciones")
    # y la función observada
    ax.plot(test.support, test.statistic, label="Observada", color="red")
    ax.set_xlabel("Distancia (m)")
    ax.set_title(f"Función ${nombre}(d)$ de Ripley")
    ax.legend()
plt.tight_layout()
plt.savefig(salida("01_puntos", "ripley-2018.png"), dpi=200, bbox_inches="tight")
plt.close()

for test, nombre in [(g_test, "G"), (f_test, "F"), (k_test, "K"), (l_test, "L")]:
    resumen[f"ripley_{nombre}_p_min"] = float(np.min(test.pvalue))

# ----------------------------------------------------------------------------
# 5. DBSCAN por año (eps = 500 m, mínimo 30 eventos)
# ----------------------------------------------------------------------------
f, axes = plt.subplots(1, 3, figsize=(18, 7))
for ax, anio in zip(axes, ANIOS):
    db_a = db_todos[db_todos["anio"] == anio].copy()
    clusterer = DBSCAN(eps=500, min_samples=30)
    clusterer.fit(db_a[["x", "y"]])
    db_a["labels"] = clusterer.labels_
    n_clusters = len(set(clusterer.labels_)) - (1 if -1 in clusterer.labels_ else 0)
    agrupado = np.mean(clusterer.labels_ != -1)
    resumen[f"dbscan_{anio}"] = (n_clusters, agrupado)

    barrios.plot(ax=ax, facecolor="none", edgecolor="grey", linewidth=0.3)
    ruido = db_a[db_a["labels"] == -1]
    nucleo = db_a[db_a["labels"] != -1]
    ax.scatter(ruido["x"], ruido["y"], s=0.3, color="lightgrey")
    ax.scatter(nucleo["x"], nucleo["y"], s=1.5, c=nucleo["labels"], cmap="tab10")
    ax.set_title(f"{anio}: {n_clusters} núcleos, {agrupado:.0%} de los eventos")
    ax.set_aspect("equal")
    ax.set_axis_off()
plt.savefig(salida("01_puntos", "dbscan-anios.png"), dpi=200, bbox_inches="tight")
plt.close()

# ----------------------------------------------------------------------------
# 6. Función L no homogénea (2018)
#    pointpats solo trae la versión homogénea. La intensidad se fija por barrio
#    (Baddeley, Møller y Waagepetersen, 2000) y la envolvente se obtiene
#    simulando procesos de Poisson no homogéneos con esa intensidad.
# ----------------------------------------------------------------------------
ventana = barrios.union_all()
area_W = ventana.area
n = len(coordinates)

# barrio de cada evento
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(coordinates[:, 0], coordinates[:, 1]), crs=barrios.crs)
idx_barrio = gpd.sjoin_nearest(pts, barrios[["geometry"]], how="left")
idx_barrio = idx_barrio[~idx_barrio.index.duplicated()]["index_right"].values


def intensidad_por_barrio(peso):
    """Intensidad constante dentro de cada barrio, proporcional a 'peso' e integrada a n eventos."""
    peso = np.asarray(peso, dtype=float)
    return n * peso / peso.sum() / barrios.geometry.area.values   # eventos por m²


def k_inhom(xy, lam, r):
    """K no homogénea, sin corrección de borde."""
    pares = cKDTree(xy).query_pairs(r.max(), output_type="ndarray")
    d = np.linalg.norm(xy[pares[:, 0]] - xy[pares[:, 1]], axis=1)
    w = 1.0 / (lam[pares[:, 0]] * lam[pares[:, 1]])
    orden = np.argsort(d)
    acum = np.concatenate([[0.0], np.cumsum(w[orden])])
    return 2 * acum[np.searchsorted(d[orden], r, side="right")] / area_W


def simular(peso, rng):
    """Poisson no homogéneo con n eventos: barrio según 'peso', posición uniforme dentro del barrio."""
    p = np.asarray(peso, dtype=float)
    p = p / p.sum()
    conteos = rng.multinomial(n, p)
    xy, barrio = [], []
    for b in np.nonzero(conteos)[0]:
        geom = barrios.geometry.iloc[b]
        x0, y0, x1, y1 = geom.bounds
        faltan, acc = conteos[b], []
        while faltan > 0:
            c = rng.uniform([x0, y0], [x1, y1], size=(faltan * 3, 2))
            c = c[shapely.contains_xy(geom, c[:, 0], c[:, 1])][:faltan]
            acc.append(c)
            faltan -= len(c)
        xy.append(np.vstack(acc))
        barrio += [b] * conteos[b]
    return np.vstack(xy), np.array(barrio)


def prueba_l_inhom(peso, r, n_sim=99):
    lam_barrio = intensidad_por_barrio(peso)
    L_obs = np.sqrt(k_inhom(coordinates, lam_barrio[idx_barrio], r) / np.pi) - r
    rng = np.random.default_rng(SEMILLA)
    L_sim = np.empty((n_sim, len(r)))
    for s in range(n_sim):
        xy_s, b_s = simular(peso, rng)
        L_sim[s] = np.sqrt(k_inhom(xy_s, lam_barrio[b_s], r) / np.pi) - r
    return L_obs, L_sim


# Intensidad A: proporcional a las viviendas
# Intensidad B: media ajustada por la binomial negativa (viviendas como exposición + covariables)
modelo_nb = smf.negativebinomial("hurto_res ~ log_tasa_hurto_per + viirs + estrato_moda",
                                 data=barrios, offset=barrios["log_viv"]).fit(disp=0)
r = np.linspace(0, 780, 40)
L_viv, Lsim_viv = prueba_l_inhom(barrios["viviendas"].values, r)
L_nb, Lsim_nb = prueba_l_inhom(modelo_nb.predict(barrios, offset=barrios["log_viv"]), r)

f, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax, (Lo, Ls, titulo) in zip(axes, [(L_viv, Lsim_viv, "Intensidad: viviendas"),
                                       (L_nb, Lsim_nb, "Intensidad: binomial negativa")]):
    lo, hi = np.percentile(Ls, [2.5, 97.5], axis=0)
    ax.fill_between(r, lo, hi, color="grey", alpha=0.3, label="Envolvente (95 %)")
    ax.plot(r, np.median(Ls, axis=0), color="cyan", label="Mediana de las simulaciones")
    ax.plot(r, Lo, color="red", label="Observada")
    ax.axhline(0, color="black", ls=":", lw=0.8)
    ax.set_xlabel("Distancia (m)")
    ax.set_title(titulo)
    ax.legend(loc="upper left")
    resumen[f"l_inhom_sobre_envolvente_{titulo.split(': ')[1]}"] = float(np.mean(Lo[1:] > hi[1:]))
axes[0].set_ylabel(r"$L_{inhom}(d) - d$")
plt.tight_layout()
plt.savefig(salida("01_puntos", "l-inhom-2018.png"), dpi=200, bbox_inches="tight")
plt.close()

# ----------------------------------------------------------------------------
# Resumen
# ----------------------------------------------------------------------------
with open(salida("01_puntos", "resumen.txt"), "w", encoding="utf-8") as fh:
    for k, v in resumen.items():
        fh.write(f"{k}: {v}\n")
        print(f"{k}: {v}")
