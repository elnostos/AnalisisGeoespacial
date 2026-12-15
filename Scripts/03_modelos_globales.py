"""
03. Modelos globales (capítulos «Modelos lineales generalizados», «Regresión
espacial» y «Modelos de regresión para dependencia espacial tipo SAR» del libro
guía).

Poisson y binomial negativa con las viviendas como exposición; MCO de la tasa
con pruebas de multiplicadores de Lagrange; modelos de rezago (SAR) y de error
(SEM) espacial. El modelo BYM2 (efecto espacial tipo CAR, con INLA) está en
bym2_inla.R, porque el libro trabaja los modelos CAR en R.

Ejecutar desde la carpeta del proyecto:  python Scripts/03_modelos_globales.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
import spreg
from libpysal import weights
import esda

from datos import cargar_panel, barrios_anio, salida, ANIOS, COVARIABLES, SEMILLA

np.random.seed(SEMILLA)
panel = cargar_panel()
w = weights.Queen.from_dataframe(barrios_anio(panel, 2018), use_index=False)
w.transform = "R"
nombres = ["hurto_personas", "viirs", "estrato"]


filas = []
for anio in ANIOS:
    db = barrios_anio(panel, anio)
    print(f"\n{'=' * 70}\n {anio}\n{'=' * 70}")

    # ------------------------------------------------------------------
    # 1. Colinealidad
    # ------------------------------------------------------------------
    X_vif = sm.add_constant(db[COVARIABLES])
    vif = {c: variance_inflation_factor(X_vif.values, i) for i, c in enumerate(X_vif.columns) if c != "const"}

    # ------------------------------------------------------------------
    # 2. Poisson con exposición (offset = log de las viviendas)
    # ------------------------------------------------------------------
    modelo_poisson = smf.glm(formula="hurto_res ~ log_tasa_hurto_per + viirs + estrato_moda",
                             data=db, family=sm.families.Poisson(),
                             offset=db["log_viv"]).fit()
    dispersion = modelo_poisson.pearson_chi2 / modelo_poisson.df_resid

    # ------------------------------------------------------------------
    # 3. Binomial negativa (NB2). Primero se estima alfa por máxima
    #    verosimilitud y luego se ajusta el GLM con ese alfa.
    # ------------------------------------------------------------------
    alfa = smf.negativebinomial("hurto_res ~ log_tasa_hurto_per + viirs + estrato_moda",
                                data=db, offset=db["log_viv"]).fit(disp=0).params["alpha"]
    X = sm.add_constant(db[COVARIABLES])
    modelo_nb = sm.GLM(db["hurto_res"], X,
                       family=sm.families.NegativeBinomial(alpha=alfa),
                       offset=db["log_viv"]).fit()
    if anio == 2018:
        print(modelo_nb.summary())
    irr = np.exp(modelo_nb.params)
    m_nb = esda.Moran(modelo_nb.resid_pearson, w, permutations=999)

    # ------------------------------------------------------------------
    # 4. MCO de la tasa con diagnósticos espaciales (I de Moran y LM)
    # ------------------------------------------------------------------
    y = db[["tasa_hurto"]].values
    Xs = db[COVARIABLES].values
    m_ols = spreg.OLS(y, Xs, w=w, spat_diag=True, moran=True,
                      name_y="tasa_hurto", name_x=nombres, name_w="reina")
    if anio == 2018:
        print(m_ols.summary)

    # ------------------------------------------------------------------
    # 5. Rezago (SAR) y error (SEM) espacial por máxima verosimilitud
    # ------------------------------------------------------------------
    #    Impactos del SAR: método «simple» (el que reporta el artículo) y «full»
    m_sar = spreg.ML_Lag(y, Xs, w=w, spat_impacts=["simple", "full"],
                         name_y="tasa_hurto", name_x=nombres, name_w="reina")
    m_sem = spreg.ML_Error(y, Xs, w=w, name_y="tasa_hurto", name_x=nombres, name_w="reina")
    if anio == 2018:
        print(m_sar.summary)
        print(m_sem.summary)
        with open(salida("03_modelos_globales", "sar_2018.txt"), "w", encoding="utf-8") as fh:
            fh.write(m_sar.summary)

    # Los mismos modelos por momentos generalizados, como en el libro (comprobación)
    m_gm_lag = spreg.GM_Lag(y, Xs, w=w, name_y="tasa_hurto", name_x=nombres)
    m_gm_err = spreg.GM_Error_Het(y, Xs, w=w, name_y="tasa_hurto", name_x=nombres)

    m_res_ols = esda.Moran(m_ols.u.flatten(), w, permutations=999)
    m_res_sar = esda.Moran(m_sar.u.flatten(), w, permutations=999)
    m_res_sem = esda.Moran(np.asarray(m_sem.e_filtered).flatten(), w, permutations=999)

    lm = {"LM_lag": m_ols.lm_lag[1], "LM_error": m_ols.lm_error[1],
          "LMr_lag": m_ols.rlm_lag[1], "LMr_error": m_ols.rlm_error[1]}

    fila = {"anio": anio, "hurtos": int(db["hurto_res"].sum()),
            "poisson_aic": modelo_poisson.aic, "poisson_dispersion": dispersion,
            "nb_alfa": alfa, "nb_aic": modelo_nb.aic,
            "irr_hurto_personas": irr["log_tasa_hurto_per"], "irr_viirs": irr["viirs"],
            "irr_estrato": irr["estrato_moda"], "moran_resid_nb": m_nb.I, "p_moran_resid_nb": m_nb.p_sim,
            "ols_r2": m_ols.r2, "ols_aic": m_ols.aic, "moran_resid_ols": m_res_ols.I,
            "sar_rho": m_sar.rho, "sar_aic": m_sar.aic, "moran_resid_sar": m_res_sar.I,
            "sem_lambda": m_sem.lam, "sem_aic": m_sem.aic, "moran_resid_sem": m_res_sem.I,
            "gm_lag_rho": float(np.ravel(m_gm_lag.rho)[0]), "gm_error_lambda": m_gm_err.betas[-1, 0],
            **{f"p_{k}": v for k, v in lm.items()},
            **{f"vif_{k}": v for k, v in vif.items()}}
    filas.append(fila)

tabla = pd.DataFrame(filas).set_index("anio").T
tabla.to_csv(salida("03_modelos_globales", "resumen_modelos_globales.csv"))
pd.set_option("display.float_format", lambda v: f"{v:.4g}")
print("\n", tabla)
