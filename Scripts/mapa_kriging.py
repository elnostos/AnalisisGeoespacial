"""Figuras del anexo: variograma y kriging de los residuos (2018), a partir de
las salidas de 05_kriging_procesos_gaussianos.py."""
import geopandas as gpd, pandas as pd, numpy as np, matplotlib.pyplot as plt, warnings
from matplotlib.colors import TwoSlopeNorm
from matplotlib_scalebar.scalebar import ScaleBar
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
R = r"C:/Users/usuario/Documents/Claude/AnalisisGeoespacial/"
O = R + "Scripts/salidas/05_geoestadistica/"   # resultados de 05_kriging_procesos_gaussianos.py

g = gpd.read_file(R + "Datos/Bases consolidadas/barrios_final.gpkg")
g = g[g.year == 2018].set_crs("EPSG:3116", allow_override=True)
b = gpd.read_file(R + "Datos/Shapefiles/barrio/Barrio.shp").to_crs("EPSG:3116")
b = b[~b.LIMITECOMU.isin(["50", "60", "70", "80", "90", "SN01", "SN02"])]
com = b.dissolve("LIMITECOMU").reset_index()

emp = pd.read_csv(O + "variograma_empirico.csv"); emp = emp[emp.year == 2018]
fit = pd.read_csv(O + "variograma_ajustado.csv"); fit = fit[fit.year == 2018]
res = pd.read_csv(O + "resumen_geoestadistica.csv").set_index("year")
kr = pd.read_csv(O + "kriging_residuos_2018.csv")

def to_grid(col):
    xs, ys = np.sort(kr.X.unique()), np.sort(kr.Y.unique())
    A = np.full((len(ys), len(xs)), np.nan)
    A[np.searchsorted(ys, kr.Y), np.searchsorted(xs, kr.X)] = kr[col]
    ext = [xs[0] - 100, xs[-1] + 100, ys[0] - 100, ys[-1] + 100]
    return A, ext

def deco(ax):
    com.boundary.plot(ax=ax, color="black", linewidth=0.5)
    ax.add_artist(ScaleBar(1, "m", length_fraction=0.2, location="lower right", box_alpha=0))
    ax.annotate("N", xy=(0.92, 0.96), xytext=(0.92, 0.88), arrowprops=dict(facecolor="black", width=3, headwidth=8),
                ha="center", va="center", fontsize=12, fontweight="bold", xycoords="axes fraction")
    ax.set_axis_off(); ax.set_aspect("equal")

def panel_variograma(ax, leyenda=9):
    ax.fill_between(emp.dist / 1000, emp.env_lo, emp.env_hi, color="0.85", label="Envolvente (99 permutaciones)")
    ax.scatter(emp.dist / 1000, emp.gamma, s=emp.np / 12, color="black", zorder=3, label="Semivarianza empírica")
    ax.plot(fit.dist / 1000, fit.gamma, color="#b2182b", lw=2, label="Modelo esférico (WLS de Cressie)")
    r = res.loc[2018]
    ax.axvline(r.rango_practico / 1000, color="#b2182b", ls="--", lw=1)
    ax.axvline(r.gp_rango_practico / 1000, color="#2166ac", ls=":", lw=1.5, label="Rango práctico del proceso gaussiano")
    ax.set_xlabel("Distancia entre centroides (km)"); ax.set_ylabel(r"Semivarianza $\gamma(h)$")
    ax.set_ylim(0, None); ax.set_xlim(0, 7.2)
    ax.legend(frameon=False, fontsize=leyenda, loc="lower right")
    ax.set_title("Variograma de los residuos del MCO", fontsize=12)

def panel_kriging(ax):
    A, ext = to_grid("pred")
    lim = np.nanmax(np.abs(A))
    im = ax.imshow(A, origin="lower", extent=ext, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim))
    plt.colorbar(im, ax=ax, shrink=0.6, label="Residuo predicho (hurtos por 1 000 viviendas)")
    deco(ax); ax.set_title("Kriging ordinario de los residuos", fontsize=12)

def panel_error(ax):
    A, ext = to_grid("sd")
    im = ax.imshow(A, origin="lower", extent=ext, cmap="Greys")
    c = g.geometry.centroid
    ax.scatter(c.x, c.y, s=3, color="#b2182b")
    plt.colorbar(im, ax=ax, shrink=0.6, label="Desviación estándar del kriging")
    deco(ax); ax.set_title("Error de predicción del kriging", fontsize=12)

# Figura completa (artículo)
fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1.15, 1, 1]})
panel_variograma(axes[0]); panel_kriging(axes[1]); panel_error(axes[2])
plt.tight_layout()
for out in [O + "kriging-residuos-2018.png"]:
    plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)

# Figuras separadas (presentación)
fig, ax = plt.subplots(figsize=(8, 4.6))
panel_variograma(ax, leyenda=10)
plt.tight_layout(); plt.savefig(O + "variograma-residuos-2018.png", dpi=300, bbox_inches="tight"); plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
panel_kriging(axes[0]); panel_error(axes[1])
plt.tight_layout(); plt.savefig(O + "kriging-mapas-2018.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Comparación con el efecto BYM2: residuo krigeado en el centroide vs exp(b_i)
e = pd.read_csv(R + "Scripts/bym2_out/efectos_bym2.csv", dtype={"codigo_barrio": str})
e = e[e.year == 2018]
gg = g.merge(e, on="codigo_barrio")
tree = cKDTree(kr[["X", "Y"]].values)
_, idx = tree.query(np.c_[gg.geometry.centroid.x, gg.geometry.centroid.y])
gg["kr"] = kr.pred.values[idx]
rho = spearmanr(gg.kr, gg.rr_b)
print("Spearman residuo krigeado vs exp(b_i) BYM2:", round(rho.statistic, 3), "p =", rho.pvalue)
print("Rango del residuo krigeado:", round(kr.pred.min(), 2), round(kr.pred.max(), 2))
