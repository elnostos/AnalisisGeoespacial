"""Figura del artículo y la presentación: densidad kernel de los hurtos a
residencia por año (2018-2020), con los límites de barrios y comunas encima.

Ejecutar desde la carpeta del proyecto:  python Scripts/mapa_kde.py
"""
import os
import matplotlib
matplotlib.use("Agg")   # figuras a archivo, sin ventanas
import matplotlib.pyplot as plt
import seaborn as sbn
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib_scalebar.scalebar import ScaleBar

from datos import cargar_panel, barrios_anio, cargar_puntos, ANIOS, RAIZ

barrios = barrios_anio(cargar_panel(), 2018)
comunas = barrios.assign(comuna=barrios["codigo_barrio"].str[:2]).dissolve("comuna")
ciudad = barrios.union_all()
puntos = cargar_puntos()


def recorte(ax, geom):
    """Trayectoria de la zona urbana, para recortar la densidad al área de estudio."""
    verts, codes = [], []
    for poly in getattr(geom, "geoms", [geom]):
        for anillo in [poly.exterior, *poly.interiors]:
            xy = list(anillo.coords)
            verts += xy
            codes += [Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY]
    return PathPatch(Path(verts, codes), transform=ax.transData, facecolor="none", edgecolor="none")


x0, y0, x1, y1 = barrios.total_bounds
pad = 300
fig, axes = plt.subplots(1, 3, figsize=(18, 7.5))
for ax, anio in zip(axes, ANIOS):
    db_a = puntos[puntos["anio"] == anio]
    sbn.kdeplot(x=db_a["x"], y=db_a["y"], levels=20, fill=True, cmap="YlOrRd",
                alpha=0.85, thresh=0.02, ax=ax, zorder=1)
    clip = recorte(ax, ciudad)
    ax.add_patch(clip)
    for col in ax.collections:
        col.set_clip_path(clip)
    # límites encima de la densidad
    barrios.boundary.plot(ax=ax, color="#3a3a3a", linewidth=0.45, zorder=3)
    comunas.boundary.plot(ax=ax, color="black", linewidth=1.1, zorder=4)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"{anio} (n = {len(db_a)})", fontsize=14)
    ax.add_artist(ScaleBar(1, "m", length_fraction=0.15, location="lower right", frameon=False))
    ax.annotate("N", xy=(0.93, 0.95), xytext=(0.93, 0.86), xycoords="axes fraction",
                arrowprops=dict(facecolor="black", width=4, headwidth=10),
                ha="center", va="center", fontsize=14, fontweight="bold")
plt.tight_layout()
for destino in ["Articulo/figuras/pp-kde-years.png", "LaTEX/Presentacion_Final/figs/pp-kde-years.png"]:
    ruta = os.path.join(RAIZ, destino)
    if os.path.isdir(os.path.dirname(ruta)):
        plt.savefig(ruta, dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(RAIZ, "Scripts", "salidas", "01_puntos", "kde-anios.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
