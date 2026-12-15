"""
02. Matriz de pesos y autocorrelación espacial (capítulos «Matriz espacial» y
«Cluster espacial» del libro guía).

Contigüidad tipo reina, rezago espacial, I de Moran global y LISA para la tasa
de hurto a residencia por 1 000 viviendas.

Ejecutar desde la carpeta del proyecto:  python Scripts/02_autocorrelacion_espacial.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # figuras a archivo, sin ventanas
import matplotlib.pyplot as plt
from libpysal import weights
import esda
from splot.esda import plot_moran, lisa_cluster, plot_local_autocorrelation

from datos import cargar_panel, barrios_anio, salida, ANIOS, SEMILLA

np.random.seed(SEMILLA)
panel = cargar_panel()
br = barrios_anio(panel, 2018)

# ----------------------------------------------------------------------------
# 1. Matriz de pesos espaciales: contigüidad tipo reina, estandarizada por filas
# ----------------------------------------------------------------------------
w = weights.Queen.from_dataframe(br, use_index=False)
w.transform = "R"
print(f"Barrios: {w.n} | vecinos promedio: {w.mean_neighbors:.2f} "
      f"(mín. {w.min_neighbors}, máx. {w.max_neighbors}) | islas: {len(w.islands)}")

# rezago espacial de la tasa
br["w_tasa_hurto"] = weights.lag_spatial(w, br["tasa_hurto"])

# ----------------------------------------------------------------------------
# 2. I de Moran global por año (999 permutaciones)
# ----------------------------------------------------------------------------
filas = []
for anio in ANIOS:
    db = barrios_anio(panel, anio)
    mi = esda.Moran(db["tasa_hurto"], w, permutations=999)
    filas.append({"anio": anio, "I": mi.I, "EI": mi.EI, "z_sim": mi.z_sim, "p_sim": mi.p_sim})
    print(f"{anio}: I = {mi.I:.3f}, p = {mi.p_sim:.3f}")

    plot_moran(mi)
    plt.savefig(salida("02_autocorrelacion", f"moran-{anio}.png"), dpi=200, bbox_inches="tight")
    plt.close()

pd.DataFrame(filas).to_csv(salida("02_autocorrelacion", "moran_global.csv"), index=False)

# ----------------------------------------------------------------------------
# 3. LISA por año
# ----------------------------------------------------------------------------
etiquetas = {1: "Alto-alto", 2: "Bajo-alto", 3: "Bajo-bajo", 4: "Alto-bajo"}
conteos = {}
f, axes = plt.subplots(1, 3, figsize=(18, 7))
for ax, anio in zip(axes, ANIOS):
    db = barrios_anio(panel, anio)
    lisa = esda.Moran_Local(db["tasa_hurto"], w, permutations=999, seed=SEMILLA)
    lisa_cluster(lisa, db, p=0.05, ax=ax)
    ax.set_title(str(anio))
    sig = lisa.p_sim < 0.05
    conteos[anio] = pd.Series(np.where(sig, pd.Series(lisa.q).map(etiquetas), "No significativo")).value_counts()
plt.savefig(salida("02_autocorrelacion", "lisa-anios.png"), dpi=200, bbox_inches="tight")
plt.close()

# Diagrama de Moran, mapa LISA y coropleta juntos (2018)
lisa = esda.Moran_Local(br["tasa_hurto"], w, permutations=999, seed=SEMILLA)
plot_local_autocorrelation(lisa, br, "tasa_hurto")
plt.savefig(salida("02_autocorrelacion", "lisa-local-2018.png"), dpi=200, bbox_inches="tight")
plt.close()

tabla = pd.DataFrame(conteos).fillna(0).astype(int)
tabla.to_csv(salida("02_autocorrelacion", "lisa_conteos.csv"))
print(tabla)
