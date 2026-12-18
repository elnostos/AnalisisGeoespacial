# Escalas espaciales del hurto a residencia en Medellín: patrones de puntos, dependencia espacial y regresión geográficamente ponderada, 2018–2020

**Trabajo del curso Análisis Geoespacial** 

Maestría en Ciencias–Estadística, Universidad Nacional de Colombia, sede Medellín

**Profesor:** Edier Aristizábal

**Autor:** Emilio Henao Bedoya · Economista · Magíster en Estudios Socioespaciales

---

## Descripción

Este repositorio contiene los archivos de Python utilizados en la realización del trabajo del curso *Análisis Geoespacial*. El proyecto se organiza en cuatro carpetas:

- **Datos:** bases de datos a nivel de barrio sobre hurto a residencias, hurto a personas, incautación de estupefacientes, capturas por tráfico o porte de estupefacientes, número de viviendas y número de personas. Incluye también archivos espaciales con la división político-administrativa en barrios y veredas de Medellín, así como la estratificación por manzana. La subcarpeta **Bases Consolidadas** contiene las versiones procesadas y limpias.
- **Scripts:** cuadernos de Jupyter (`.ipynb`) del análisis, escritos con las librerías proporcionadas por el curso de Análisis Geoespacial [libro guía del curso](https://edieraristizabal.github.io/AnalisisGeoespacial/libro/intro.html): patrones de puntos, autocorrelación espacial, modelos globales (Poisson, binomial negativa, MCO, SAR, SEM), BYM2 en R, GWR y MGWR, y un anexo exploratorio de kriging y procesos gaussianos. Ver `Scripts/LEEME.md` para el orden de ejecución; los resultados quedan en `Scripts/salidas/` (los del modelo BYM2, en `Scripts/salidas/bym2/`).
- **Articulo:** versión final del artículo en PDF.
- **Presentaciones:** presentaciones con los avances del proyecto.

### Preparación y carga de los datos

- `Scripts/00_preparacion_datos.ipynb` **genera** la base consolidada `Datos/Bases consolidadas/barrios_final.gpkg`. Une el shapefile de barrios con el estrato modal (moda ponderada por área de las manzanas), la radiancia nocturna VIIRS y el NDVI de Google Earth Engine, y los conteos de hurtos, viviendas y población; fusiona los barrios institucionales o pequeños con su vecino más cercano (232 unidades) y pasa la base a formato largo (barrio × año). Solo hay que ejecutarlo si cambian las fuentes originales.
- `Scripts/datos.ipynb` **solo carga** las bases consolidadas (`barrios_final.gpkg` y `base_puntos.xlsx`) y calcula las variables derivadas (tasas y logaritmos). Los cuadernos del análisis lo llaman con `%run datos.ipynb`.

## Fuentes de información

- Sistema de Información para la Seguridad y la Convivencia (SISC)
- Departamento Administrativo Nacional de Estadística (DANE)
- Alcaldía de Medellín (cartografía de barrios y estratificación)
- Google Earth Engine (radiancia nocturna VIIRS de NOAA y NDVI)

## Uso de inteligencia artificial

Se usó un asistente de inteligencia artificial generativa (Claude, de Anthropic) como apoyo en la organización del código, en la revisión de la redacción y en la organización del repositorio de GitHub. El autor revisó todo el contenido.

## Licencia

- **Código** (cuadernos de Jupyter y scripts de R): licencia MIT.
- **Artículo, presentaciones y figuras:** licencia Creative Commons Atribución 4.0 Internacional (CC BY 4.0).
- **Datos:** provienen de fuentes públicas (SISC, DANE, Alcaldía de Medellín y NOAA vía Google Earth Engine) y su uso está sujeto a los términos de cada fuente. Las bases consolidadas son elaboración propia a partir de ellas.

Ver el archivo [LICENSE](LICENSE) para los detalles.

---

© 2026 Emilio Henao Bedoya.
