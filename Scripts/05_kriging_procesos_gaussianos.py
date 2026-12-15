"""
05. Ejercicio exploratorio: kriging y procesos gaussianos (capítulos «Kriging
con Python» y «Procesos Gaussianos con Python» del libro guía).

ADVERTENCIA. El kriging y los procesos gaussianos son para campos continuos. El
hurto a residencia es un proceso de eventos ligado a las viviendas, de modo que
no se interpola la tasa. Como ejercicio de clase, se analizan los residuos del
MCO de la tasa, ubicados en el centroide de cada barrio, sin corregir el cambio
de soporte (de área a punto).

Pasos:
  1. Tendencia: MCO de la tasa con las tres covariables (statsmodels).
  2. Variograma experimental de los residuos y envolvente de 99 permutaciones
     (scikit-gstat).
  3. Modelos esférico y exponencial ajustados por mínimos cuadrados ponderados
     con pesos de Cressie, N(h) / gamma(h)^2.
  4. Kriging con deriva externa (las covariables como deriva), resuelto con el
     sistema de kriging universal del libro, [Gamma F; F' 0][lambda; mu] =
     [gamma0; f0], y evaluado por validación cruzada dejando uno fuera.
  5. Kriging ordinario de los residuos sobre una malla de 200 m (scikit-gstat).
  6. Proceso gaussiano espacial Y(s) = x(s)'beta + w(s) + e(s), con kernel
     exponencial (Matérn, nu = 1/2) más ruido blanco (scikit-learn). Las
     covariables entran por mínimos cuadrados generalizados factibles y los
     hiperparámetros se estiman por máxima verosimilitud.

Ejecutar desde la carpeta del proyecto:  python Scripts/05_kriging_procesos_gaussianos.py
"""
import numpy as np
import pandas as pd
import shapely
import statsmodels.api as sm
from scipy.stats import multivariate_normal
import skgstat as skg
from skgstat import Variogram, OrdinaryKriging
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel

from datos import cargar_panel, barrios_anio, salida, ANIOS, COVARIABLES, SEMILLA

rng = np.random.default_rng(SEMILLA)
panel = cargar_panel()
MAXLAG, N_LAGS = 7200, 18          # intervalos de 400 m hasta 7.2 km


def metricas(obs, pred):
    e = obs - pred
    return {"RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
            "R2": 1 - np.sum(e ** 2) / np.sum((obs - obs.mean()) ** 2)}


def variograma(coords, valores, modelo):
    """Variograma de Matheron con ajuste ponderado de Cressie: sigma = gamma / sqrt(N)."""
    V = Variogram(coords, valores, estimator="matheron", model=modelo, bin_func="even",
                  n_lags=N_LAGS, maxlag=MAXLAG, use_nugget=True, fit_method="trf")
    sigma = V.experimental / np.sqrt(V.bin_count)
    V.fit_sigma = sigma
    V.fit(force=True)
    return V


def sse_cressie(V):
    """Suma de cuadrados ponderada (criterio de gstat, fit.method = 2)."""
    modelo = V.fitted_model(V.bins)
    return np.sum(V.bin_count / modelo ** 2 * (V.experimental - modelo) ** 2)


def gamma_modelo(V):
    """Variograma ajustado por scikit-gstat, en forma vectorizada (mismas fórmulas
    de skgstat.models). Devuelve una función gamma(h) para matrices de distancias."""
    r, c0, b = V.parameters[:3]
    if V.model.__name__ == "spherical":
        def gamma(h):
            return np.where(h <= r, b + c0 * (1.5 * h / r - 0.5 * (h / r) ** 3), b + c0)
    else:                                             # exponencial, rango efectivo = 3a
        def gamma(h):
            return b + c0 * (1 - np.exp(-3 * h / r))
    return gamma


def kriging_universal(Gamma_obs, z, F_obs, gamma0, f0):
    """Kriging universal (deriva externa) en un punto, como en el libro:
    [Gamma F; F' 0] [lambda; mu] = [gamma0; f0]."""
    n, p = F_obs.shape
    A = np.block([[Gamma_obs, F_obs], [F_obs.T, np.zeros((p, p))]])
    b = np.concatenate([gamma0, f0])
    sol = np.linalg.solve(A, b)
    lam, mu = sol[:n], sol[n:]
    return lam @ z, lam @ b[:n] + mu @ f0              # predicción y varianza de kriging


def ajustar_gp(coords, y, X, n_iter=10):
    """Proceso gaussiano con tendencia: alterna MCG factibles para beta y máxima
    verosimilitud (scikit-learn) para los hiperparámetros del kernel."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    v0 = np.var(y - X @ beta)
    kernel = C(v0 / 2) * Matern(length_scale=1000, length_scale_bounds=(50, 2e4), nu=0.5) \
        + WhiteKernel(noise_level=v0 / 2)
    for _ in range(n_iter):
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3,
                                      random_state=SEMILLA, normalize_y=False)
        gp.fit(coords, y - X @ beta)
        Sigma = gp.kernel_(coords)
        Si = np.linalg.inv(Sigma)
        beta_nuevo = np.linalg.solve(X.T @ Si @ X, X.T @ Si @ y)
        kernel = gp.kernel_
        if np.max(np.abs(beta_nuevo - beta)) < 1e-6:
            beta = beta_nuevo
            break
        beta = beta_nuevo
    loglik = multivariate_normal(mean=X @ beta, cov=gp.kernel_(coords)).logpdf(y)
    return gp, beta, loglik


def hiperparametros(gp):
    k = gp.kernel_
    return {"sigma2": k.k1.k1.constant_value, "phi": k.k1.k2.length_scale, "tau2": k.k2.noise_level}


# Malla de 200 m recortada al área urbana
urbano = barrios_anio(panel, 2018).union_all()
x0, y0, x1, y1 = urbano.bounds
xx, yy = np.meshgrid(np.arange(x0 + 100, x1, 200), np.arange(y0 + 100, y1, 200))
dentro = shapely.contains_xy(urbano, xx.ravel(), yy.ravel())
malla = np.column_stack([xx.ravel()[dentro], yy.ravel()[dentro]])

filas, emp_todos, fit_todos = [], [], []
for anio in ANIOS:
    db = barrios_anio(panel, anio)
    coords = np.column_stack([db.centroid.x, db.centroid.y])
    y = db["tasa_hurto"].values
    X = sm.add_constant(db[COVARIABLES]).values
    n = len(y)

    # ------------------------------------------------------------------
    # 1. Tendencia: MCO
    # ------------------------------------------------------------------
    ols = sm.OLS(y, X).fit()
    res = ols.resid
    h = ols.get_influence().hat_matrix_diag
    pred_ols = y - res / (1 - h)                       # predicción dejando uno fuera
    aic_ols = -2 * ols.llf + 2 * (X.shape[1] + 1)      # beta y sigma^2

    # ------------------------------------------------------------------
    # 2-3. Variograma de los residuos, envolvente y modelo
    # ------------------------------------------------------------------
    ajustes = {m: variograma(coords, res, m) for m in ["spherical", "exponential"]}
    sse = {m: sse_cressie(V) for m, V in ajustes.items()}
    mejor = min(sse, key=sse.get)
    V = ajustes[mejor]
    rango, meseta, pepita = V.parameters[:3]            # rango efectivo, meseta parcial, pepita

    env = np.array([Variogram(coords, rng.permutation(res), estimator="matheron", bin_func="even",
                              n_lags=N_LAGS, maxlag=MAXLAG, fit_method=None).experimental
                    for _ in range(99)])
    env_lo, env_hi = env.min(axis=0), env.max(axis=0)
    bajo_env = V.bins[V.experimental < env_lo]

    emp_todos.append(pd.DataFrame({"year": anio, "dist": V.bins - 200, "gamma": V.experimental,
                                   "np": V.bin_count, "env_lo": env_lo, "env_hi": env_hi}))
    h_fit = np.linspace(0, MAXLAG, 200)
    fit_todos.append(pd.DataFrame({"year": anio, "dist": h_fit, "gamma": V.fitted_model(h_fit)}))

    # ------------------------------------------------------------------
    # 4. Kriging con deriva externa: validación cruzada dejando uno fuera
    # ------------------------------------------------------------------
    gamma = gamma_modelo(V)
    Gamma = gamma(cdist(coords, coords))
    np.fill_diagonal(Gamma, 0.0)                      # gamma(0) = 0
    pred_ked = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        pred_ked[i], _ = kriging_universal(Gamma[np.ix_(m, m)], y[m], X[m], Gamma[m, i], X[i])
    print(f"  {anio}: variograma y kriging con deriva externa listos", flush=True)

    # ------------------------------------------------------------------
    # 5. Kriging ordinario de los residuos sobre la malla (2018)
    # ------------------------------------------------------------------
    if anio == 2018:
        ok = OrdinaryKriging(V, min_points=5, max_points=n, mode="exact")
        campo = ok.transform(malla[:, 0], malla[:, 1])
        s2 = ok.sigma
        pd.DataFrame({"X": malla[:, 0], "Y": malla[:, 1], "pred": campo, "sd": np.sqrt(s2)}) \
            .to_csv(salida("05_geoestadistica", "kriging_residuos_2018.csv"), index=False)

    # ------------------------------------------------------------------
    # 6. Proceso gaussiano con tendencia (scikit-learn)
    # ------------------------------------------------------------------
    gp, beta_gp, loglik = ajustar_gp(coords, y, X)
    print(f"  {anio}: proceso gaussiano ajustado", flush=True)
    hp = hiperparametros(gp)
    aic_gp = -2 * loglik + 2 * (X.shape[1] + 3)

    # validación cruzada dejando uno fuera con los hiperparámetros fijos
    pred_gp = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        Sigma = gp.kernel_(coords[m])
        Si = np.linalg.inv(Sigma)
        b = np.linalg.solve(X[m].T @ Si @ X[m], X[m].T @ Si @ y[m])
        gp_i = GaussianProcessRegressor(kernel=gp.kernel_, optimizer=None, normalize_y=False)
        gp_i.fit(coords[m], y[m] - X[m] @ b)
        # se predice solo la parte espacial w(s); el ruido blanco no se interpola
        k_star = gp.kernel_.k1(coords[i:i + 1], coords[m])
        pred_gp[i] = X[i] @ b + (k_star @ gp_i.alpha_)[0]

    mo, mk, mg = metricas(y, pred_ols), metricas(y, pred_ked), metricas(y, pred_gp)
    fila = {"year": anio, "modelo_vario": mejor, "pepita": pepita, "meseta_parcial": meseta,
            "rango_practico": rango, "razon_pepita": pepita / (pepita + meseta),
            "bins_bajo_envolvente_m": list(np.round(bajo_env - 200)),
            "gp_sigma2": hp["sigma2"], "gp_phi": hp["phi"], "gp_tau2": hp["tau2"],
            "gp_rango_practico": 3 * hp["phi"], "gp_aic": aic_gp, "ols_aic": aic_ols,
            "delta_aic": aic_ols - aic_gp, "gp_beta_estrato": beta_gp[3], "ols_beta_estrato": ols.params[3],
            **{f"loo_{k.lower()}_ols": v for k, v in mo.items()},
            **{f"loo_{k.lower()}_ked": v for k, v in mk.items()},
            **{f"loo_{k.lower()}_gp": v for k, v in mg.items()}}
    filas.append(fila)
    print(f"{anio}: variograma {mejor}, pepita {pepita:.2f}, meseta parcial {meseta:.2f}, "
          f"rango {rango:.0f} m | GP: phi {hp['phi']:.0f} m, rango práctico {3 * hp['phi']:.0f} m, "
          f"AIC {aic_gp:.1f} vs MCO {aic_ols:.1f} | R2 LOO MCO {mo['R2']:.3f}, KED {mk['R2']:.3f}, GP {mg['R2']:.3f}")

resumen = pd.DataFrame(filas)
resumen.to_csv(salida("05_geoestadistica", "resumen_geoestadistica.csv"), index=False)
pd.concat(emp_todos).to_csv(salida("05_geoestadistica", "variograma_empirico.csv"), index=False)
pd.concat(fit_todos).to_csv(salida("05_geoestadistica", "variograma_ajustado.csv"), index=False)
print(resumen.set_index("year").T)
