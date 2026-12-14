"""Servicio de prediccion del monto de un award de GrantMatch.

Un investigador (o el tablero de GrantMatch) manda los datos de un award tal
como los conoce al momento de otorgarse y recibe el monto estimado en USD.
Desde psets/proyecto/, despues de python servicio/exportar_modelo.py:

    uvicorn servicio.api:app --port 8000

La documentacion interactiva queda en el puerto 8000, ruta /docs.

El servicio esta instrumentado: mide la latencia y el codigo de cada
prediccion (en /metricas), guarda cada prediccion en monitoreo/predicciones.jsonl
con el award_key para unirla despues con el monto real (monitoreo/desempeno.py)
y, en /deriva, dice el PSI de funder y escala de los ultimos awards contra el
entrenamiento (monitoreo/deriva.py).
"""
import json
import os
import time
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

# Las features se calculan con las mismas funciones del entrenamiento, no con una copia
from modelado.pipeline_proyecto import CATEGORICAS, COLUMNAS, agregar_features
from monitoreo.deriva import MonitorDeDeriva

AQUI = Path(__file__).resolve().parent
RUTA_MODELO = Path(os.environ.get("RUTA_MODELO", AQUI / "modelo.joblib"))
# El numero de version de "grantmatch-monto" viaja junto al modelo: el contenedor
# no necesita llegar al servidor de MLflow para saber que version sirve.
RUTA_VERSION = Path(os.environ.get("RUTA_VERSION", AQUI / "modelo_version.txt"))
RUTA_REGISTRO = Path(os.environ.get("RUTA_REGISTRO", AQUI.parent / "monitoreo" / "predicciones.jsonl"))
RUTA_REFERENCIA = Path(os.environ.get("RUTA_REFERENCIA", AQUI.parent / "monitoreo" / "referencia_deriva.json"))

# El modelo se carga una sola vez, al arrancar el servicio
estado = {"modelo": None, "version": "desconocida"}
if RUTA_MODELO.exists():
    estado["modelo"] = joblib.load(RUTA_MODELO)
    if RUTA_VERSION.exists():
        estado["version"] = RUTA_VERSION.read_text(encoding="utf-8").strip()

# La referencia de deriva la deja python -m monitoreo.simular_deriva, con la
# ventana y el umbral elegidos en la simulacion. Sin ella, /deriva responde 503.
estado["monitor"] = None
if RUTA_REFERENCIA.exists():
    referencia = json.loads(RUTA_REFERENCIA.read_text(encoding="utf-8"))
    estado["monitor"] = MonitorDeDeriva(referencia, referencia["ventana"], referencia["umbral"])

# El momento que queda en el registro: monitoreo/simular_lote.py lo cambia por
# la noche simulada del lote.
ahora = datetime.now

app = FastAPI(title="Monto estimado de un award (GrantMatch)")


class Metricas:
    """Las metricas del sistema, en memoria: una latencia y un codigo por
    cada peticion a /predecir."""

    def __init__(self):
        self.latencias_ms = []
        self.codigos = []

    def registrar(self, latencia_ms, codigo):
        self.latencias_ms.append(latencia_ms)
        self.codigos.append(codigo)

    def resumen(self):
        hay_datos = len(self.latencias_ms) > 0
        codigos = np.array(self.codigos)
        return {
            "peticiones": int(len(codigos)),
            "errores_validacion": int((codigos == 422).sum()),
            "errores_servidor": int((codigos >= 500).sum()),
            "latencia_p50_ms": round(float(np.percentile(self.latencias_ms, 50)), 2) if hay_datos else None,
            "latencia_p95_ms": round(float(np.percentile(self.latencias_ms, 95)), 2) if hay_datos else None,
        }


metricas = Metricas()


@app.middleware("http")
async def medir(request: Request, call_next):
    """Mide cada peticion a /predecir: cuanto tarda y con que codigo responde."""
    if request.url.path != "/predecir":
        return await call_next(request)
    inicio = time.perf_counter()
    respuesta = await call_next(request)
    metricas.registrar((time.perf_counter() - inicio) * 1000, respuesta.status_code)
    return respuesta


class Award(BaseModel):
    """Lo que se sabe de un award en el momento en que se otorga."""
    award_key: Optional[str] = None  # la llave del warehouse, para unir luego con el monto real
    funder_name: str
    fecha_inicio: date
    fecha_fin: date
    funding_type: Optional[str] = None
    lead_institution_type: Optional[str] = None
    institutions_count: int = Field(default=1, ge=0)
    has_description: bool = False

    @model_validator(mode="after")
    def fecha_fin_despues_de_inicio(self):
        if self.fecha_fin <= self.fecha_inicio:
            raise ValueError("fecha_fin debe ser posterior a fecha_inicio")
        return self


def construir_features(award: Award) -> pd.DataFrame:
    """Una fila con las columnas que recibe el modelo, calculadas igual que al entrenar."""
    datos = pd.DataFrame([{
        "funder_name": award.funder_name,
        "funding_type": award.funding_type,
        "lead_institution_type": award.lead_institution_type,
        "institutions_count": award.institutions_count,
        "has_description": int(award.has_description),
        "duration_days": (award.fecha_fin - award.fecha_inicio).days,
    }])
    return agregar_features(datos)[COLUMNAS]


def funder_conocido(funder):
    """Si el modelo vio este funder al entrenar. Un funder nuevo se codifica
    como ceros y se estima solo con el resto de las features. None si el modelo
    no es el pipeline de modelado/ (en las pruebas)."""
    try:
        codificador = estado["modelo"].named_steps["preparar"].named_transformers_["categoricas"].named_steps["codificar"]
    except (AttributeError, KeyError):
        return None
    return bool(funder in codificador.categories_[CATEGORICAS.index("funder_name")])


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_cargado": estado["modelo"] is not None, "version_modelo": estado["version"]}


@app.get("/metricas")
def ver_metricas():
    return metricas.resumen()


@app.get("/deriva")
def ver_deriva():
    if estado["monitor"] is None:
        raise HTTPException(status_code=503, detail="No hay referencia de deriva: corre python -m monitoreo.simular_deriva")
    return estado["monitor"].estado()


@app.post("/predecir")
def predecir(award: Award):
    if estado["modelo"] is None:
        raise HTTPException(status_code=503, detail="El modelo no esta cargado: corre servicio/exportar_modelo.py")
    datos = construir_features(award)
    log_monto = float(estado["modelo"].predict(datos)[0])
    monto = 10 ** log_monto
    if estado["monitor"] is not None:
        estado["monitor"].registrar(datos.iloc[0])

    salida = {
        "monto_estimado_usd": round(monto),
        "log10_monto": round(log_monto, 4),
        # Entre la mitad y el doble: en validacion, ~62 % de los awards quedan dentro de ese rango
        "rango_factor_2_usd": [round(monto / 2), round(monto * 2)],
    }
    id_prediccion = uuid.uuid4().hex
    RUTA_REGISTRO.parent.mkdir(parents=True, exist_ok=True)
    with open(RUTA_REGISTRO, "a", encoding="utf-8") as archivo:
        archivo.write(json.dumps({
            "id_prediccion": id_prediccion,
            "momento": ahora().isoformat(),
            "version_modelo": estado["version"],
            **award.model_dump(mode="json"),
            "duration_days": (award.fecha_fin - award.fecha_inicio).days,
            "funder_conocido": funder_conocido(award.funder_name),
            "log10_monto": salida["log10_monto"],
        }) + "\n")
    return {"id_prediccion": id_prediccion, **salida, "version_modelo": estado["version"]}
