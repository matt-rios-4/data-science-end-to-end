"""Preparacion de los datos de mi proyecto, lista para produccion.

Las features que decidiste en tu notebook de la sesion pasada viven aqui,
dentro de funciones. Desde la Semana 10, tus notebooks de experimentos
importan este archivo en vez de copiar el codigo:

    from pipeline_proyecto import cargar_y_dividir, construir_preparacion

Para comprobar que corre de principio a fin, sin notebook:

    python3 pipeline_proyecto.py
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Archivo de la Sesion 1 (features_proyecto.py): una fila por award con monto en USD, con las
# 2 features nuevas (duracion_anios, escala_apoyo) y el objetivo en log10.
datos = pd.read_csv("../../semana-09-sesion-01/plantilla-features/awards_features.csv")
datos["award_start_date"] = pd.to_datetime(datos["award_start_date"])
datos["has_description"] = datos["has_description"].astype(int)

# Paso 1: clasificacion de columnas. Solo entran las que existen cuando el funder otorga el award.
# Fuera a proposito: funded_outputs_count, citas, publicaciones (se conocen despues = fuga),
# amount/currency (son el objetivo en otra forma).
OBJETIVO = "log_amount_usd"
NUMERICAS = ["duracion_anios", "institutions_count"]
CATEGORICAS = ["escala_apoyo", "funder_name", "funding_type", "lead_institution_type"]
YA_LISTAS = ["has_description"]

# Paso 2: el modelo estima el monto de awards NUEVOS, es decir, predice hacia adelante:
# se divide por fecha, no al azar. Un award sin fecha de inicio no se puede ubicar en el tiempo.
datos = datos[datos["award_start_date"].notna()].copy()
CORTE = pd.Timestamp("2020-01-01")
es_prueba = datos["award_start_date"] >= CORTE

X = datos[NUMERICAS + CATEGORICAS + YA_LISTAS]
y = datos[OBJETIVO]
X_ent, X_prueba, y_ent, y_prueba = X[~es_prueba], X[es_prueba], y[~es_prueba], y[es_prueba]
print(f"Corte: {CORTE.date()}. Entrenamiento: {datos.loc[~es_prueba, 'award_start_date'].min().date()} a "
      f"{datos.loc[~es_prueba, 'award_start_date'].max().date()} ({len(X_ent)} awards); prueba: "
      f"{datos.loc[es_prueba, 'award_start_date'].min().date()} a {datos.loc[es_prueba, 'award_start_date'].max().date()} "
      f"({len(X_prueba)} awards, {len(X_prueba) / len(X):.0%})")

# Paso 3: el pipeline. Todo se aprende solo con entrenamiento.
preparacion = ColumnTransformer([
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

X_ent_listo = preparacion.fit_transform(X_ent)
X_prueba_listo = preparacion.transform(X_prueba)
print("Entrenamiento:", X_ent_listo.shape, "Prueba:", X_prueba_listo.shape)
print(list(preparacion.get_feature_names_out()))

# Comprobacion extra: el pipeline entrega columnas utiles. Error en log10 del monto
# (0,3 = el monto estimado se equivoca por un factor ~2).
base = DummyRegressor(strategy="median").fit(X_ent_listo, y_ent)
modelo = Ridge(alpha=1.0).fit(X_ent_listo, y_ent)
print(f"\nMAE en prueba, siempre la mediana: {mean_absolute_error(y_prueba, base.predict(X_prueba_listo)):.3f}")
print(f"MAE en prueba, Ridge con el pipeline: {mean_absolute_error(y_prueba, modelo.predict(X_prueba_listo)):.3f}")

nuevos_funders = set(X_prueba["funder_name"]) - set(X_ent["funder_name"])
print(f"Funders en prueba que el entrenamiento nunca vio: {len(nuevos_funders)} (handle_unknown='ignore' los deja en 0)")
