"""Entrena el modelo final de GrantMatch, mide su error y lo registra como una
version nueva de "grantmatch-monto" en el registro de modelos de MLflow.

Desde psets/proyecto/, con el servidor de MLflow levantado (puerto 5050):

    python -m servicio.registrar_modelo        # gradient boosting, 100 arboles (el modelo final)
    python -m servicio.registrar_modelo 50     # otro numero de arboles

Cada vez que lo corres se crea una version nueva, con su corrida y su metrica:
ninguna reemplaza a otra. Para ponerla en produccion, usa servicio/promover.py.
"""
import hashlib
import logging
import os
import sys

import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import CORTE, cargar_y_dividir, preparacion, ruta_datos

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "grantmatch-monto"
EXPERIMENTO = "grantmatch-registro"


def huella(ruta):
    """Una huella corta del archivo de datos, para saber con cuales se entreno."""
    with open(ruta, "rb") as archivo:
        return hashlib.md5(archivo.read()).hexdigest()[:12]


if __name__ == "__main__":
    n_arboles = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
    mlflow.set_experiment(EXPERIMENTO)

    X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir()
    modelo = Pipeline([
        ("preparar", preparacion()),
        ("modelo", GradientBoostingRegressor(n_estimators=n_arboles, random_state=42)),
    ])

    with mlflow.start_run(run_name=f"gradient boosting {n_arboles} arboles"):
        modelo.fit(X_ent, y_ent)
        mae_prueba = mean_absolute_error(y_prueba, modelo.predict(X_prueba))
        mlflow.log_params({
            "n_estimators": n_arboles,
            "fecha_corte": str(CORTE.date()),
            "huella_datos": huella(ruta_datos()),
            "filas_entrenamiento": len(X_ent),
            "filas_prueba": len(X_prueba),
        })
        mlflow.log_metrics({
            "mae_log_prueba": mae_prueba,
            "mae_log_entrenamiento": mean_absolute_error(y_ent, modelo.predict(X_ent)),
            "factor_prueba": 10 ** mae_prueba,
        })
        info = mlflow.sklearn.log_model(modelo, "modelo", registered_model_name=NOMBRE, serialization_format="cloudpickle")

    print(f"Version {info.registered_model_version} de {NOMBRE}: {n_arboles} arboles, "
          f"MAE log10 de prueba {mae_prueba:.4f} (factor {10 ** mae_prueba:.2f}x)")
