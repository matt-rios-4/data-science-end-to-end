"""Preparacion de los datos de GrantMatch para el modelo de monto.

El modelo estima el monto (en USD) de un award en el momento en que un funder lo
otorga. Este modulo tiene lo que usan los notebooks de modelado y el servicio:

    from pipeline_proyecto import cargar_y_dividir, construir_preparacion

Los datos salen de la OBT de GrantMatch (Semana 8) con las dos features de la
Semana 9 (duracion_anios y escala_apoyo). Una fila por award.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OBJETIVO = "log_amount_usd"
NUMERICAS = ["duracion_anios", "institutions_count"]
CATEGORICAS = ["escala_apoyo", "funder_name", "funding_type", "lead_institution_type"]
YA_LISTAS = ["has_description"]
COLUMNAS = NUMERICAS + CATEGORICAS + YA_LISTAS

# El modelo predice hacia adelante: entrena con awards anteriores a esta fecha
# y se prueba con los que empiezan desde ella.
CORTE = pd.Timestamp("2020-01-01")

# Como agrupa funding_type la feature escala_apoyo (ver Semana 9, Sesion 1).
ESCALA = {
    "fellowship": "individual",
    "career_development": "individual",
    "training": "individual",
    "cooperative_agreement": "centro",
    "program": "centro",
    "contract": "centro",
}

AQUI = Path(__file__).resolve().parent
RUTAS_DATOS = [
    AQUI.parent / "data" / "processed" / "awards_features.csv",
    AQUI.parents[2] / "laboratorios" / "semana-09-sesion-01" / "plantilla-features" / "awards_features.csv",
]


def ruta_datos():
    """Primer archivo de datos que exista: data/processed/ o el de la Semana 9."""
    for ruta in RUTAS_DATOS:
        if ruta.exists():
            return ruta
    raise FileNotFoundError(f"No encuentro awards_features.csv en: {[str(r) for r in RUTAS_DATOS]}")


def agregar_features(awards):
    """Calcula duracion_anios y escala_apoyo a partir de las columnas crudas
    duration_days y funding_type. Es la misma funcion que usa el servicio."""
    awards = awards.copy()
    awards["duracion_anios"] = awards["duration_days"] / 365.25
    awards["escala_apoyo"] = awards["funding_type"].map(ESCALA).fillna("proyecto")
    return awards


def cargar_awards(ruta=None):
    """Awards con monto en USD, con fecha de inicio y con las features ya calculadas."""
    awards = pd.read_csv(ruta or ruta_datos())
    awards["award_start_date"] = pd.to_datetime(awards["award_start_date"])
    awards["has_description"] = awards["has_description"].astype(int)
    awards = agregar_features(awards)
    awards[OBJETIVO] = np.log10(awards["amount_usd"])
    return awards[awards["award_start_date"].notna()].reset_index(drop=True)


def dividir_por_fecha(awards, corte=CORTE):
    """Entrenamiento: awards que empiezan antes del corte. Prueba: desde el corte."""
    es_prueba = awards["award_start_date"] >= corte
    X, y = awards[COLUMNAS], awards[OBJETIVO]
    return X[~es_prueba], X[es_prueba], y[~es_prueba], y[es_prueba]


def preparacion():
    """Imputa, escala y codifica. Se aprende solo con entrenamiento."""
    return ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), NUMERICAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAS),
        ("ya_listas", "passthrough", YA_LISTAS),
    ])


def construir_preparacion():
    """La preparacion de los notebooks de modelado (mismo objeto que preparacion())."""
    return preparacion()


def cargar_y_dividir(ruta=None):
    """Carga los awards y los divide por fecha: X_ent, X_prueba, y_ent, y_prueba.
    Es lo unico que necesitan los notebooks de modelado para empezar."""
    return dividir_por_fecha(cargar_awards(ruta))
