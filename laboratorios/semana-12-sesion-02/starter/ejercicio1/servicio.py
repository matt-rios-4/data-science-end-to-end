"""Servicio de prediccion de la tarifa: el modelo detras de una API.

Cuando el pasajero elige su destino, la app manda el viaje como JSON a
/predecir y recibe la tarifa estimada en la misma respuesta. Para levantarlo
en el Codespace, desde esta carpeta y despues de python entrenar.py:

    uvicorn servicio:app --port 8000

La documentacion interactiva queda en el puerto 8000, ruta /docs.
"""

import os
from datetime import datetime
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from features_taxis import agregar_features
from preparacion_taxis import CATEGORICAS, NUMERICAS, YA_LISTAS

RUTA_MODELO = os.environ.get("RUTA_MODELO", "modelo_tarifa.joblib")

# El modelo se carga una sola vez, al arrancar el servicio, y no en cada
# peticion: leer el archivo tarda mucho mas que predecir.
modelo = None
if os.path.exists(RUTA_MODELO):
    modelo = joblib.load(RUTA_MODELO)

app = FastAPI(title="Tarifa estimada de taxis")


class Viaje(BaseModel):
    """Lo que la app sabe de un viaje antes de que empiece."""
    # La fecha (como datetime, para que una fecha mal escrita se rechace) y las
    # zonas son obligatorias; distancia_km, pasajeros y metodo_pago pueden
    # llegar vacios (la preparacion los imputa)
    fecha_hora_inicio: datetime
    zona_origen: str
    zona_destino: str
    distancia_km: Optional[float] = None
    pasajeros: Optional[float] = None
    metodo_pago: Optional[str] = None


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_cargado": modelo is not None}


@app.post("/predecir")
def predecir(viaje: Viaje):
    # El viaje, como DataFrame de una fila, con las mismas features del entrenamiento
    datos = agregar_features(pd.DataFrame([viaje.model_dump()]))
    datos[["distancia_km", "pasajeros"]] = datos[["distancia_km", "pasajeros"]].astype(float)
    tarifa = modelo.predict(datos[NUMERICAS + YA_LISTAS + CATEGORICAS])[0]

    return {"tarifa_estimada": round(float(tarifa), 2)}
