# Cuadernos del análisis

Hurto a residencia en Medellín, 2018–2020. Curso Análisis Geoespacial, Universidad Nacional de Colombia, sede Medellín.

Los cuadernos siguen el código del [libro guía del curso](https://edieraristizabal.github.io/AnalisisGeoespacial/libro/intro.html) (Aristizábal, 2024): las mismas librerías y la misma forma de llamarlas. Se abren desde la carpeta `Scripts/`, se ejecutan en orden y dejan sus resultados en `Scripts/salidas/`. Cada cuaderno carga los datos con `%run datos.ipynb`.

| Cuaderno | Contenido | Capítulo del libro | Librerías |
|---|---|---|---|
| `datos.ipynb` | Carga del panel de barrios y de los eventos; variables derivadas | — | geopandas |
| `01_patrones_puntos.ipynb` | Centrografía, densidad kernel, cuadrantes, funciones G, F, K y L, DBSCAN y función L no homogénea | Patrón de puntos | pointpats, scikit-learn |
| `02_autocorrelacion_espacial.ipynb` | Matriz de contigüidad tipo reina, I de Moran y LISA | Matriz espacial; Cluster espacial | libpysal, esda, splot |
| `03_modelos_globales.ipynb` | Poisson y binomial negativa con exposición; MCO, pruebas LM, SAR y SEM | Modelos lineales generalizados; Regresión espacial; SAR | statsmodels, spreg |
| `bym2_inla.R` | Binomial negativa con efecto espacial BYM2 | CAR; procesos gaussianos con INLA (el libro los trabaja en R) | INLA, spdep |
| `04_gwr_mgwr.ipynb` | GWR y MGWR, anchos de banda en vecinos y en metros, coeficientes locales | Regresión Ponderada Geográficamente | mgwr |
| `05_kriging_procesos_gaussianos.ipynb` | Anexo exploratorio: variograma, kriging con deriva externa, kriging ordinario y proceso gaussiano de los residuos | Kriging con Python; Procesos Gaussianos con Python | scikit-gstat, scikit-learn |
| `mapa_kde.ipynb`, `mapa_bym2.ipynb`, `mapa_kriging.ipynb` | Figuras del artículo: densidad kernel, BYM2 y anexo | — | matplotlib, seaborn |

Para ejecutarlos todos desde la terminal, dentro de `Scripts/`:

```
jupyter nbconvert --to notebook --execute --inplace 01_patrones_puntos.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_autocorrelacion_espacial.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_modelos_globales.ipynb
Rscript bym2_inla.R ..
jupyter nbconvert --to notebook --execute --inplace 04_gwr_mgwr.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_kriging_procesos_gaussianos.ipynb
```

Notas:

- El kriging y el proceso gaussiano no aplican al tipo de dato (eventos ligados a viviendas, no un campo continuo). Se usan como ejercicio de clase sobre los residuos del MCO, en los centroides de los barrios.
- `03_modelos_globales.ipynb` estima el SAR y el SEM por máxima verosimilitud (`ML_Lag`, `ML_Error`), que son los que reporta el artículo, y también por momentos generalizados (`GM_Lag`, `GM_Error_Het`), como en el libro, a modo de comprobación.
- `04_gwr_mgwr.ipynb` tarda varios minutos por la MGWR.
- Dependencias de Python: `geopandas pointpats libpysal esda splot spreg mgwr statsmodels scikit-learn scikit-gstat seaborn matplotlib-scalebar openpyxl jupyter`.
