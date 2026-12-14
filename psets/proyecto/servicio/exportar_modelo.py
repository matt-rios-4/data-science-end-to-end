"""Exporta el modelo con el alias "produccion" desde el registro de MLflow.

Se corre desde psets/proyecto/, con el servidor de MLflow levantado:

    python servicio/exportar_modelo.py

Deja tres archivos junto a este script: modelo.joblib (el modelo),
modelo_version.txt (el numero de su version en el registro) y
modelo_info.json (la corrida y su metrica). La imagen de Docker lleva el
modelo y su version adentro: el contenedor no necesita llegar a MLflow para
saber que version sirve. Los archivos se regeneran con este script y no se
suben a git.
"""
import json
import logging
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "grantmatch-monto"
ALIAS = "produccion"
AQUI = Path(__file__).resolve().parent

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
cliente = MlflowClient()
version = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
corrida = cliente.get_run(version.run_id)

modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}/{version.version}")
joblib.dump(modelo, AQUI / "modelo.joblib")
(AQUI / "modelo_version.txt").write_text(f"{version.version}\n", encoding="utf-8")

info = {
    "nombre": NOMBRE,
    "version": version.version,
    "run_id": version.run_id,
    "mae_log_prueba": corrida.data.metrics.get("mae_log_prueba"),
    "huella_datos": corrida.data.params.get("huella_datos"),
}
(AQUI / "modelo_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(f"{NOMBRE}@{ALIAS}: version {version.version} (corrida {version.run_id[:12]}) exportada a {AQUI / 'modelo.joblib'}")
