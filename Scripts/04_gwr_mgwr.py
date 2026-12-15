"""
04. Regresión geográficamente ponderada (capítulo «Regresión Ponderada
Geográficamente (GWR)» del libro guía).

GWR con ancho de banda adaptativo (kernel bicuadrado) y MGWR con un ancho de
banda por covariable. La GWR se ajusta en la escala original (coeficientes
interpretables) y, junto con la MGWR, en la escala estandarizada para comparar
el AICc.

Ejecutar desde la carpeta del proyecto:  python Scripts/04_gwr_mgwr.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # figuras a archivo, sin ventanas
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from mgwr.gwr import GWR, MGWR
from mgwr.sel_bw import Sel_BW
from libpysal import weights
import esda

from datos import cargar_panel, barrios_anio, salida, ANIOS, COVARIABLES, SEMILLA

np.float = float   # compatibilidad de mgwr con numpy reciente, como en el libro
np.random.seed(SEMILLA)
panel = cargar_panel()
w = weights.Queen.from_dataframe(barrios_anio(panel, 2018), use_index=False)
w.transform = "R"
etiquetas = ["Intercepto", "Hurto a personas", "Luz nocturna (VIIRS)", "Estrato"]

filas, coeficientes = [], []
for anio in ANIOS:
    db = barrios_anio(panel, anio)
    print(f"\n{'=' * 70}\n {anio}\n{'=' * 70}")

    # coordenadas de los centroides
    u = db.centroid.x
    v = db.centroid.y
    g_coords = list(zip(u, v))
    g_y = db["tasa_hurto"].values.reshape((-1, 1))
    g_X = db[COVARIABLES].values

    # ------------------------------------------------------------------
    # 1. GWR en la escala original
    # ------------------------------------------------------------------
    gwr_selector = Sel_BW(g_coords, g_y, g_X)
    gwr_bw = gwr_selector.search()
    gwr_results = GWR(g_coords, g_y, g_X, gwr_bw).fit()
    if anio == 2018:
        gwr_results.summary()
    m_gwr = esda.Moran(gwr_results.resid_response.flatten(), w, permutations=999)

    # ------------------------------------------------------------------
    # 2. GWR y MGWR estandarizadas (misma escala para comparar el AICc)
    # ------------------------------------------------------------------
    scaler = StandardScaler()
    g_X_std = scaler.fit_transform(g_X)
    g_y_std = (g_y - g_y.mean()) / g_y.std()

    gwr_std_bw = Sel_BW(g_coords, g_y_std, g_X_std).search()
    gwr_std_results = GWR(g_coords, g_y_std, g_X_std, gwr_std_bw).fit()

    mgwr_selector = Sel_BW(g_coords, g_y_std, g_X_std, multi=True)
    mgwr_bw = mgwr_selector.search()
    mgwr_results = MGWR(g_coords, g_y_std, g_X_std, mgwr_selector).fit()
    if anio == 2018:
        mgwr_results.summary()
    m_mgwr = esda.Moran(mgwr_results.resid_response.flatten(), w, permutations=999)

    # coeficientes de la MGWR en la escala original
    params_orig = mgwr_results.params.copy()
    for j in range(1, params_orig.shape[1]):
        params_orig[:, j] = mgwr_results.params[:, j] * g_y.std() / scaler.scale_[j - 1]
    params_orig[:, 0] = mgwr_results.params[:, 0] * g_y.std() + g_y.mean() \
        - (params_orig[:, 1:] * scaler.mean_).sum(axis=1)

    # anchos de banda en metros: mediana de la distancia al k-ésimo vecino
    tree = cKDTree(np.column_stack([u, v]))
    def en_metros(k):
        d, _ = tree.query(np.column_stack([u, v]), k=int(k) + 1)   # el primero es el propio barrio
        return float(np.median(d[:, -1]))

    filas.append({"anio": anio,
                  "gwr_bw": gwr_bw, "gwr_bw_m": en_metros(gwr_bw), "gwr_r2": gwr_results.R2,
                  "gwr_aicc": gwr_results.aicc, "moran_resid_gwr": m_gwr.I, "p_moran_resid_gwr": m_gwr.p_sim,
                  "gwr_std_bw": gwr_std_bw, "gwr_std_r2": gwr_std_results.R2, "gwr_std_aicc": gwr_std_results.aicc,
                  "mgwr_r2": mgwr_results.R2, "mgwr_aicc": mgwr_results.aicc,
                  "delta_aicc_gwr_mgwr": gwr_std_results.aicc - mgwr_results.aicc,
                  "moran_resid_mgwr": m_mgwr.I, "p_moran_resid_mgwr": m_mgwr.p_sim,
                  **{f"mgwr_bw_{e}": b for e, b in zip(["intercepto", "hurto_personas", "viirs", "estrato"], mgwr_bw)},
                  **{f"mgwr_bw_m_{e}": en_metros(b) for e, b in zip(["intercepto", "hurto_personas", "viirs", "estrato"], mgwr_bw)}})

    coef = pd.DataFrame({"codigo_barrio": db["codigo_barrio"], "anio": anio})
    for j, e in enumerate(["intercepto", "hurto_personas", "viirs", "estrato"]):
        coef[f"gwr_{e}"] = gwr_results.params[:, j]
        coef[f"mgwr_{e}"] = params_orig[:, j]
    # t filtrados por pruebas múltiples: 0 = no significativo
    coef[[f"gwr_t_{j}" for j in range(4)]] = gwr_results.filter_tvals()
    coef[[f"mgwr_t_{j}" for j in range(4)]] = mgwr_results.filter_tvals()
    coeficientes.append(coef)

    # ------------------------------------------------------------------
    # 3. Mapas de coeficientes (2018); gris = no significativo
    # ------------------------------------------------------------------
    if anio == 2018:
        for nombre, params, tvals, bws in [("gwr", gwr_results.params, gwr_results.filter_tvals(), [gwr_bw] * 4),
                                           ("mgwr", params_orig, mgwr_results.filter_tvals(), mgwr_bw)]:
            fig, axes = plt.subplots(1, 3, figsize=(19, 6))
            for i, ax in enumerate(axes):
                col = f"{nombre}_coef_{i + 1}"
                db[col] = params[:, i + 1]
                db.plot(column=col, cmap="coolwarm", ax=ax, legend=True,
                        edgecolor="grey", linewidth=0.2, legend_kwds={"shrink": 0.6})
                no_sig = tvals[:, i + 1] == 0
                if no_sig.any():
                    db[no_sig].plot(color="lightgrey", ax=ax, edgecolor="grey", linewidth=0.2)
                ax.set_title(f"{etiquetas[i + 1]} (ancho de banda: {int(bws[i + 1])})")
                ax.set_axis_off()
            plt.tight_layout()
            plt.savefig(salida("04_gwr_mgwr", f"{nombre}-coeficientes-2018.png"), dpi=200, bbox_inches="tight")
            plt.close()

tabla = pd.DataFrame(filas).set_index("anio").T
tabla.to_csv(salida("04_gwr_mgwr", "resumen_gwr_mgwr.csv"))
pd.concat(coeficientes).to_csv(salida("04_gwr_mgwr", "coeficientes_locales.csv"), index=False)
pd.set_option("display.float_format", lambda x: f"{x:.4g}")
print("\n", tabla)
