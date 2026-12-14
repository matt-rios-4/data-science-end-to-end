"""Simula deriva de datos y deriva conceptual sobre los awards de prueba, mide
el PSI y el MAE de cada una, y guarda la referencia del monitor de deriva.
Desde psets/proyecto/, con servicio/modelo.joblib exportado:

    python -m monitoreo.simular_deriva

Una "ventana" son VENTANA awards, lo que el servicio guarda para calcular el
PSI. Cada escenario son 200 ventanas tomadas al azar de los awards de prueba
(los que empiezan desde 2020), con semillas 0 a 199:

- normal: nada cambio. Dice cuanto se mueve el PSI solo por azar.
- datos: cambia lo que llega (la mezcla de funders: mas awards de NIH), pero
  no lo que se paga.
- conceptual: los awards llegan igual y el monto que se paga sube 40 %.

La referencia del monitor es la mezcla de la prueba (awards desde 2020), no la
del entrenamiento: un servicio que arranca hoy recibe awards como los de la
prueba. Contra la referencia de entrenamiento, hasta las ventanas normales
dan un PSI de funder cercano a 0.38 (la mezcla de funders menores cambio), y
la alerta estaria siempre encendida (ver docs/monitoreo.md).

Deja monitoreo/referencia_deriva.json (la referencia, la ventana y el umbral
que lee el servicio) y monitoreo/simulacion_deriva.csv (la tabla).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modelado.pipeline_proyecto import COLUMNAS, OBJETIVO, agregar_features, cargar_awards, dividir_por_fecha
from monitoreo.deriva import FEATURES_MONITOREADAS, OTROS, proporciones, psi

CARPETA = Path(__file__).parent
RUTA_MODELO = CARPETA.parent / "servicio" / "modelo.joblib"
RUTA_REFERENCIA = CARPETA / "referencia_deriva.json"
RUTA_TABLA = CARPETA / "simulacion_deriva.csv"

VENTANA = 100
SEMANAS = 200
UMBRAL = 0.20
MIN_FUNDER = 0.03   # un funder es categoria propia si tiene al menos esta fraccion del entrenamiento


def construir_referencia(entrenamiento):
    """Las categorias de funder_name (los funders grandes, y "otros") y de
    escala_apoyo, con sus proporciones en el entrenamiento."""
    frecuencia = entrenamiento["funder_name"].value_counts(normalize=True)
    categorias = {
        "funder_name": sorted(frecuencia[frecuencia >= MIN_FUNDER].index) + [OTROS],
        "escala_apoyo": sorted(entrenamiento["escala_apoyo"].unique()) + [OTROS],
    }
    referencia = {
        feature: {
            "categorias": lista,
            "proporciones": [float(p) for p in proporciones(list(entrenamiento[feature]), lista)],
        }
        for feature, lista in categorias.items()
    }
    referencia.update({"ventana": VENTANA, "umbral": UMBRAL})
    return referencia


def medir(ventana, referencia, modelo, aumento=1.0):
    """PSI de las dos features, y MAE y sesgo (real - estimado, en log10) del
    modelo. `aumento` multiplica el monto real: la deriva conceptual."""
    real = ventana[OBJETIVO] + np.log10(aumento)
    error = real - modelo.predict(ventana[COLUMNAS])
    medidas = {
        "psi_" + feature: psi(
            referencia[feature]["proporciones"],
            proporciones(list(ventana[feature]), referencia[feature]["categorias"]),
        )
        for feature in FEATURES_MONITOREADAS
    }
    return {**medidas, "mae": error.abs().mean(), "sesgo": error.mean()}


def ventana_normal(prueba, semilla, pesos=None):
    return prueba.sample(VENTANA, replace=True, weights=pesos, random_state=semilla)


def escenarios(prueba):
    """Cada escenario: una funcion que arma la ventana de una semilla, y el
    aumento del monto real que aplica."""
    mas_nih = np.where(prueba["funder_name"] == "National Institutes of Health", 8, 1)
    return {
        "normal": (lambda s: ventana_normal(prueba, s), 1.0),
        "datos: 8 veces mas awards de NIH": (lambda s: ventana_normal(prueba, s, mas_nih), 1.0),
        "conceptual: monto +40 %": (lambda s: ventana_normal(prueba, s), 1.4),
    }


if __name__ == "__main__":
    modelo = joblib.load(RUTA_MODELO)
    awards = cargar_awards()
    entrenamiento = awards[awards["award_start_date"] < "2020-01-01"]
    prueba = awards[awards["award_start_date"] >= "2020-01-01"]
    referencia = construir_referencia(prueba)

    filas = []
    for nombre, (armar, aumento) in escenarios(prueba).items():
        medidas = pd.DataFrame([medir(armar(semilla), referencia, modelo, aumento) for semilla in range(SEMANAS)])
        filas.append({"escenario": nombre, **medidas.mean().round(4).to_dict(),
                      "psi_funder_maximo": round(medidas["psi_funder_name"].max(), 4),
                      "psi_funder_p95": round(medidas["psi_funder_name"].quantile(0.95), 4),
                      "alerta_con_umbral": round(float(((medidas["psi_funder_name"] > UMBRAL)
                                                        | (medidas["psi_escala_apoyo"] > UMBRAL)).mean()), 3)})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RUTA_TABLA, index=False)
    RUTA_REFERENCIA.write_text(json.dumps(referencia, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(tabla.to_string(index=False))
    print(f"\nVentana de {VENTANA} awards, umbral {UMBRAL}. Referencia guardada en {RUTA_REFERENCIA.name}.")
