"""
Carga de datos común a los scripts del análisis.

Hurto a residencia en Medellín, 2018-2020.
Curso Análisis Geoespacial, Universidad Nacional de Colombia, sede Medellín.

Cada script de la carpeta importa este módulo:
    from datos import cargar_panel, cargar_puntos, barrios_anio, RUTA_SALIDAS
"""
import os
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd

warnings.filterwarnings("ignore")

# Rutas relativas a la carpeta del proyecto (la que contiene Datos/ y Scripts/)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATOS = os.path.join(RAIZ, "Datos")
RUTA_SALIDAS = os.path.join(RAIZ, "Scripts", "salidas")
os.makedirs(RUTA_SALIDAS, exist_ok=True)

CRS = "EPSG:3116"          # MAGNA-SIRGAS / Colombia Bogotá (metros)
ANIOS = [2018, 2019, 2020]
SEMILLA = 42
COVARIABLES = ["log_tasa_hurto_per", "viirs", "estrato_moda"]


def cargar_panel():
    """Panel de 232 barrios x 3 años con las variables derivadas del modelo."""
    panel = gpd.read_file(os.path.join(RUTA_DATOS, "Bases consolidadas", "barrios_final.gpkg"))
    panel = panel.set_crs(CRS, allow_override=True)   # el gpkg no trae CRS
    panel["log_viv"] = np.log(panel["viviendas"])
    panel["tasa_hurto"] = panel["hurto_res"] / panel["viviendas"] * 1000
    panel["tasa_hurto_per"] = panel["hurto_per"] / panel["poblacion"] * 1000
    panel["log_tasa_hurto_per"] = np.log1p(panel["tasa_hurto_per"])
    return panel


def barrios_anio(panel, anio):
    """Barrios de un año, con índice 0..n-1 (el mismo orden en los tres años)."""
    return panel[panel["year"] == anio].reset_index(drop=True)


def cargar_puntos():
    """Eventos georreferenciados de hurto a residencia (coordenadas planas)."""
    puntos = pd.read_excel(os.path.join(RUTA_DATOS, "Bases consolidadas", "base_puntos.xlsx"))
    db = gpd.GeoDataFrame(puntos,
                          geometry=gpd.points_from_xy(puntos["plana_x"], puntos["plana_y"]),
                          crs=CRS)
    db["x"] = db.geometry.x
    db["y"] = db.geometry.y
    return db


def salida(*partes):
    """Ruta dentro de Scripts/salidas/."""
    ruta = os.path.join(RUTA_SALIDAS, *partes)
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    return ruta
