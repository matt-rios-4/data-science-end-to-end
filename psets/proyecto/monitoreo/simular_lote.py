"""Simula el lote que estima los awards cuando empiezan, y la publicacion
tardia de sus montos reales. Desde psets/proyecto/, con servicio/modelo.joblib
exportado:

    python -m monitoreo.simular_lote

En produccion, el servicio estima el monto de un award cuando se otorga, y su
verdad solo llega si el funder publica el monto despues. Para tener esa
verdad, la simulacion toma los awards de prueba (desde 2020), que si tienen
monto: cada uno entra el dia que empieza, el servicio lo estima esa noche sin
mirar el monto, y el monto "se publica" entre 30 y 730 dias despues (una
demora inventada, con semilla fija).

Deja monitoreo/predicciones.jsonl (lo escribe el servicio) y
monitoreo/montos_publicados.csv (award_key, monto real y cuando se publico).
Los dos se borran antes de empezar.
"""
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from modelado.pipeline_proyecto import cargar_awards

CARPETA = Path(__file__).parent
RUTA_MONTOS = CARPETA / "montos_publicados.csv"
LIMITE = 600  # awards de prueba que se simulan (una muestra con semilla fija)


def peticion(award):
    """El award como lo manda el lote: con sus fechas de inicio y de fin."""
    inicio = award["award_start_date"].date()
    cuerpo = {
        "award_key": award["award_key"],
        "funder_name": award["funder_name"],
        "fecha_inicio": inicio.isoformat(),
        "fecha_fin": (inicio + timedelta(days=int(award["duration_days"]))).isoformat(),
        "institutions_count": int(award["institutions_count"]),
        "has_description": bool(award["has_description"]),
    }
    for campo in ["funding_type", "lead_institution_type"]:
        if not pd.isna(award[campo]):
            cuerpo[campo] = award[campo]
    return cuerpo


if __name__ == "__main__":
    import servicio.api as api

    for ruta in [api.RUTA_REGISTRO, RUTA_MONTOS]:
        ruta.unlink(missing_ok=True)

    awards = cargar_awards()
    prueba = awards[(awards["award_start_date"] >= "2020-01-01") & (awards["duration_days"] > 0)]
    prueba = prueba.sample(min(LIMITE, len(prueba)), random_state=13).sort_values("award_start_date")

    cliente = TestClient(api.app)
    for award in prueba.to_dict("records"):
        noche = award["award_start_date"].to_pydatetime() + timedelta(hours=2)
        api.ahora = lambda noche=noche: noche
        cliente.post("/predecir", json=peticion(award)).raise_for_status()

    # Dos filas que llegan sin funder, como las de una ingesta rota.
    for _ in range(2):
        cliente.post("/predecir", json={"funding_type": "grant"})

    demora = np.random.default_rng(13).integers(30, 731, len(prueba))
    pd.DataFrame({
        "award_key": prueba["award_key"].to_numpy(),
        "amount_usd": prueba["amount_usd"].to_numpy(),
        "fecha_publicacion": (prueba["award_start_date"] + pd.to_timedelta(demora, unit="D")).dt.date.to_numpy(),
    }).to_csv(RUTA_MONTOS, index=False)

    print(f"{len(prueba)} awards estimados, del {prueba['award_start_date'].min():%Y-%m-%d} "
          f"al {prueba['award_start_date'].max():%Y-%m-%d}")
    print("Metricas del sistema:", cliente.get("/metricas").json())
