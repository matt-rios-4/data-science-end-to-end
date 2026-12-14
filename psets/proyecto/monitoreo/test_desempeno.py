"""Pruebas de monitoreo/desempeno.py. Desde la raiz del repositorio:

    pytest psets/proyecto -v

Cada prueba arma sus propias estimaciones y montos, escritos a mano.
"""
import pandas as pd

from monitoreo.desempeno import MAE_REFERENCIA, alertas, por_periodo, unir


def predicciones_de_prueba():
    return pd.DataFrame({
        "award_key": ["A", "B", "C", "D"],
        "momento": ["2024-03-01T02:00:00", "2024-06-01T02:00:00", "2025-01-10T02:00:00", "2025-02-01T02:00:00"],
        "version_modelo": ["1", "1", "1", "1"],
        "log10_monto": [6.0, 5.0, 6.0, 5.5],
        "funder_conocido": [True, True, False, True],
    })


def montos_de_prueba():
    # A se publico a tiempo, B se publica despues de "hoy", C no se publica
    return pd.DataFrame({
        "award_key": ["A", "B"],
        "amount_usd": [10 ** 6.5, 10 ** 5.0],
        "fecha_publicacion": ["2024-12-01", "2026-01-01"],
    })


def test_solo_une_el_monto_ya_publicado_hasta_hoy():
    unidas = unir(predicciones_de_prueba(), montos_de_prueba(), "2025-06-30")
    assert list(unidas["con_verdad"]) == [True, False, False, False]
    assert abs(unidas.loc[0, "error"] - 0.5) < 1e-9
    assert abs(unidas.loc[0, "sesgo"] - 0.5) < 1e-9  # el real es mayor: se subestimo


def test_ignora_las_estimaciones_posteriores_a_hoy():
    unidas = unir(predicciones_de_prueba(), montos_de_prueba(), "2024-12-31")
    assert list(unidas["award_key"]) == ["A", "B"]


def test_por_periodo_calcula_cobertura_y_funder_desconocido():
    unidas = unir(predicciones_de_prueba(), montos_de_prueba(), "2025-06-30")
    tabla = por_periodo(unidas)
    assert tabla.loc[(2024, "1"), "estimaciones"] == 2
    assert tabla.loc[(2024, "1"), "cobertura"] == 0.5
    assert tabla.loc[(2025, "1"), "funder_desconocido"] == 0.5


def test_alertas_cuando_el_error_pasa_el_maximo():
    tabla = pd.DataFrame(
        {"estimaciones": [100], "con_verdad": [100], "mae_log": [2 * MAE_REFERENCIA],
         "mediana_log": [5.6], "funder_desconocido": [0.0]},
        index=pd.MultiIndex.from_tuples([(2026, "1")], names=["periodo", "version_modelo"]),
    )
    assert any("MAE" in mensaje for mensaje in alertas(tabla))


def test_sin_suficientes_estimaciones_no_alerta():
    tabla = pd.DataFrame(
        {"estimaciones": [3], "con_verdad": [3], "mae_log": [5.0],
         "mediana_log": [9.0], "funder_desconocido": [1.0]},
        index=pd.MultiIndex.from_tuples([(2026, "1")], names=["periodo", "version_modelo"]),
    )
    assert alertas(tabla) == []
