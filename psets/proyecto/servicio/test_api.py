"""Pruebas del servicio de GrantMatch. Se corren desde la raiz del repositorio con:

    pytest psets/proyecto -v

TestClient manda peticiones a la API sin levantar un servidor. Las pruebas
reemplazan el modelo exportado por uno pequeno que siempre estima log10 = 6
(un millon de dolares): revisan el contrato de la API, no la calidad del
modelo, y no necesitan servicio/modelo.joblib (que no existe en GitHub Actions).
"""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import COLUMNAS, agregar_features, preparacion
from monitoreo.deriva import MonitorDeDeriva
from servicio import api

AWARD = {
    "funder_name": "National Science Foundation",
    "funding_type": "grant",
    "lead_institution_type": "education",
    "institutions_count": 1,
    "has_description": True,
    "fecha_inicio": "2026-01-01",
    "fecha_fin": "2029-01-01",
}


def modelo_de_prueba():
    awards = agregar_features(pd.DataFrame([{
        "funder_name": "National Science Foundation", "funding_type": "grant",
        "lead_institution_type": "education", "institutions_count": 1,
        "has_description": 1, "duration_days": 1095.0,
    }] * 2))
    modelo = Pipeline([("preparar", preparacion()), ("modelo", DummyRegressor(strategy="constant", constant=6.0))])
    modelo.fit(awards[COLUMNAS], [6.0, 6.0])
    return modelo


@pytest.fixture
def cliente(monkeypatch, tmp_path):
    monkeypatch.setitem(api.estado, "modelo", modelo_de_prueba())
    monkeypatch.setitem(api.estado, "version", "7")  # una version inventada, sin servidor de MLflow
    monkeypatch.setitem(api.estado, "monitor", None)
    monkeypatch.setattr(api, "RUTA_REGISTRO", tmp_path / "predicciones.jsonl")  # no escribe en monitoreo/
    monkeypatch.setattr(api, "metricas", api.Metricas())
    return TestClient(api.app)


def test_salud(cliente):
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "modelo_cargado": True, "version_modelo": "7"}


def test_predecir_devuelve_el_monto_del_modelo_de_prueba(cliente):
    respuesta = cliente.post("/predecir", json=AWARD)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    id_prediccion = cuerpo.pop("id_prediccion")
    assert len(id_prediccion) == 32
    assert cuerpo == {
        "monto_estimado_usd": 1_000_000,
        "log10_monto": 6.0,
        "rango_factor_2_usd": [500_000, 2_000_000],
        "version_modelo": "7",
    }


def test_cada_prediccion_dice_que_version_la_calculo(cliente):
    assert cliente.post("/predecir", json=AWARD).json()["version_modelo"] == "7"


def test_cada_prediccion_queda_en_el_registro(cliente):
    respuesta = cliente.post("/predecir", json={**AWARD, "award_key": "G123"}).json()
    lineas = api.RUTA_REGISTRO.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 1
    registro = json.loads(lineas[0])
    assert registro["id_prediccion"] == respuesta["id_prediccion"]
    assert registro["award_key"] == "G123"
    assert registro["version_modelo"] == "7"
    assert registro["log10_monto"] == 6.0


def test_las_metricas_cuentan_peticiones_y_errores_de_validacion(cliente):
    assert cliente.get("/metricas").json()["latencia_p95_ms"] is None
    cliente.post("/predecir", json=AWARD)
    cliente.post("/predecir", json={**AWARD, "institutions_count": -1})
    metricas = cliente.get("/metricas").json()
    assert metricas["peticiones"] == 2
    assert metricas["errores_validacion"] == 1
    assert metricas["errores_servidor"] == 0
    assert metricas["latencia_p95_ms"] > 0


def test_deriva_sin_referencia_responde_503(cliente):
    assert cliente.get("/deriva").status_code == 503


def test_deriva_dice_el_psi_de_los_ultimos_awards(cliente, monkeypatch):
    referencia = {
        "funder_name": {"categorias": ["National Science Foundation", "otros"], "proporciones": [0.5, 0.5]},
        "escala_apoyo": {"categorias": ["proyecto", "otros"], "proporciones": [0.5, 0.5]},
    }
    monkeypatch.setitem(api.estado, "monitor", MonitorDeDeriva(referencia, ventana=2, umbral=0.30))
    cliente.post("/predecir", json=AWARD)
    cliente.post("/predecir", json=AWARD)
    estado = cliente.get("/deriva").json()
    assert estado["awards_en_ventana"] == 2
    assert estado["alerta"] is True  # los dos awards son del mismo funder: la mezcla cambio


def test_un_award_sin_funder_se_rechaza(cliente):
    award = AWARD.copy()
    award.pop("funder_name")
    assert cliente.post("/predecir", json=award).status_code == 422


def test_fecha_fin_anterior_al_inicio_se_rechaza(cliente):
    award = {**AWARD, "fecha_inicio": "2029-01-01", "fecha_fin": "2026-01-01"}
    assert cliente.post("/predecir", json=award).status_code == 422


def test_las_features_del_servicio_son_las_del_entrenamiento():
    # 2026-01-01 a 2029-01-01 son 1096 dias; un cooperative_agreement entra como "centro"
    datos = api.construir_features(api.Award(**{**AWARD, "funding_type": "cooperative_agreement"}))
    assert list(datos.columns) == COLUMNAS
    assert datos.loc[0, "duracion_anios"] == pytest.approx(1096 / 365.25)
    assert datos.loc[0, "escala_apoyo"] == "centro"


def test_sin_modelo_responde_503(monkeypatch):
    monkeypatch.setitem(api.estado, "modelo", None)
    assert TestClient(api.app).post("/predecir", json=AWARD).status_code == 503
