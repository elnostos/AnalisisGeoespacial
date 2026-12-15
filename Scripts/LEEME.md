# Scripts del análisis

Hurto a residencia en Medellín, 2018–2020. Curso Análisis Geoespacial, Universidad Nacional de Colombia, sede Medellín.

Los scripts siguen el código del [libro guía del curso](https://edieraristizabal.github.io/AnalisisGeoespacial/libro/intro.html) (Aristizábal, 2024): las mismas librerías y la misma forma de llamarlas. Se ejecutan desde la carpeta del proyecto, en orden, y dejan sus resultados en `Scripts/salidas/`.

| Script | Contenido | Capítulo del libro | Librerías |
|---|---|---|---|
| `datos.py` | Carga del panel de barrios y de los eventos; variables derivadas | — | geopandas |
| `01_patrones_puntos.py` | Centrografía, densidad kernel, cuadrantes, funciones G, F, K y L, DBSCAN y función L no homogénea | Patrón de puntos | pointpats, scikit-learn |
| `02_autocorrelacion_espacial.py` | Matriz de contigüidad tipo reina, I de Moran y LISA | Matriz espacial; Cluster espacial | libpysal, esda, splot |
| `03_modelos_globales.py` | Poisson y binomial negativa con exposición; MCO, pruebas LM, SAR y SEM | Modelos lineales generalizados; Regresión espacial; SAR | statsmodels, spreg |
| `bym2_inla.R` | Binomial negativa con efecto espacial BYM2 | CAR; procesos gaussianos con INLA (el libro los trabaja en R) | INLA, spdep |
| `04_gwr_mgwr.py` | GWR y MGWR, anchos de banda en vecinos y en metros, coeficientes locales | Regresión Ponderada Geográficamente | mgwr |
| `05_kriging_procesos_gaussianos.py` | Anexo exploratorio: variograma, kriging con deriva externa, kriging ordinario y proceso gaussiano de los residuos | Kriging con Python; Procesos Gaussianos con Python | scikit-gstat, PyKrige, scikit-learn |
| `mapa_kde.py`, `mapa_bym2.py`, `mapa_kriging.py` | Figuras del artículo: densidad kernel, BYM2 y anexo | — | matplotlib, seaborn |

```
python Scripts/01_patrones_puntos.py
python Scripts/02_autocorrelacion_espacial.py
python Scripts/03_modelos_globales.py
Rscript Scripts/bym2_inla.R .
python Scripts/04_gwr_mgwr.py
python Scripts/05_kriging_procesos_gaussianos.py
```

Notas:

- El kriging y el proceso gaussiano no aplican al tipo de dato (eventos ligados a viviendas, no un campo continuo). Se usan como ejercicio de clase sobre los residuos del MCO, en los centroides de los barrios.
- `03_modelos_globales.py` estima el SAR y el SEM por máxima verosimilitud (`ML_Lag`, `ML_Error`), que son los que reporta el artículo, y también por momentos generalizados (`GM_Lag`, `GM_Error_Het`), como en el libro, a modo de comprobación.
- Dependencias de Python: `geopandas pointpats libpysal esda splot spreg mgwr statsmodels scikit-learn scikit-gstat pykrige seaborn openpyxl`.
