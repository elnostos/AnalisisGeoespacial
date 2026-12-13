import geopandas as gpd, pandas as pd, numpy as np, matplotlib.pyplot as plt, warnings
from matplotlib.colors import TwoSlopeNorm, BoundaryNorm, ListedColormap
from matplotlib_scalebar.scalebar import ScaleBar
warnings.filterwarnings('ignore')
R = r"C:/Users/usuario/Documents/Claude/AnalisisGeoespacial/"
g = gpd.read_file(R + "Datos/Bases consolidadas/barrios_final.gpkg")
g = g[g.year == 2018][["codigo_barrio", "geometry"]].to_crs("EPSG:3116")
b = gpd.read_file(R + "Datos/Shapefiles/barrio/Barrio.shp").to_crs("EPSG:3116")
b = b[~b.LIMITECOMU.isin(["50","60","70","80","90","SN01","SN02"])]
com = b.dissolve("LIMITECOMU").reset_index()
e = pd.read_csv(R + "Scripts/bym2_out/efectos_bym2.csv", dtype={"codigo_barrio": str})
e = e[e.year == 2018]
g = g.merge(e, on="codigo_barrio")
assert len(g) == 232, len(g)

def deco(ax):
    com.boundary.plot(ax=ax, color="black", linewidth=0.6)
    ax.add_artist(ScaleBar(1, "m", length_fraction=0.2, location="lower right", box_alpha=0))
    ax.annotate("N", xy=(0.92, 0.96), xytext=(0.92, 0.88), arrowprops=dict(facecolor="black", width=3, headwidth=8),
                ha="center", va="center", fontsize=12, fontweight="bold", xycoords="axes fraction")
    ax.set_axis_off(); ax.set_aspect("equal")

fig, axes = plt.subplots(1, 2, figsize=(12, 7.2))
ax = axes[0]
v = g.rr_b
norm = TwoSlopeNorm(vcenter=1, vmin=min(v.min(), 0.99), vmax=max(v.max(), 1.01))
g.plot(column="rr_b", cmap="RdBu_r", norm=norm, ax=ax, edgecolor="grey", linewidth=0.2,
       legend=True, legend_kwds={"shrink": 0.6, "label": r"$\exp(b_i)$"})
deco(ax); ax.set_title("Riesgo relativo del efecto espacial", fontsize=12)

ax = axes[1]
bounds = [0, 0.1, 0.2, 0.8, 0.9, 1.0]
cmap = ListedColormap(["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"])
g.plot(column="p_b_pos", cmap=cmap, norm=BoundaryNorm(bounds, cmap.N), ax=ax, edgecolor="grey", linewidth=0.2,
       legend=True, legend_kwds={"shrink": 0.6, "label": r"$P(b_i > 0 \mid \mathbf{y})$", "ticks": bounds})
deco(ax); ax.set_title(r"Probabilidad posterior de $b_i > 0$", fontsize=12)
plt.tight_layout()
for out in ["Articulo/figuras/bym2-efecto-2018.png", "LaTEX/Presentacion_Final/figs/bym2-efecto-2018.png"]:
    plt.savefig(R + out, dpi=300, bbox_inches="tight")
print("RR range", round(v.min(), 3), round(v.max(), 3),
      "| P>0.9:", int((g.p_b_pos > 0.9).sum()), " P<0.1:", int((g.p_b_pos < 0.1).sum()))
# zonas: comunas con mayor exceso
b2 = gpd.read_file(R + "Datos/Shapefiles/barrio/Barrio.shp")[["CODIGO", "NOMBRE", "LIMITECOMU"]]
g2 = g.merge(b2, left_on="codigo_barrio", right_on="CODIGO", how="left")
print(g2.groupby("LIMITECOMU").agg(rr=("rr_b", "mean"), alto=("p_b_pos", lambda s: (s > 0.9).sum()),
                                     bajo=("p_b_pos", lambda s: (s < 0.1).sum())).round(2).to_string())
