"""Pruebas de pipeline_proyecto.py. Se corren desde la raiz del repositorio con:

    pytest psets/proyecto -v

Cada prueba arma sus propios awards (un DataFrame de pocas filas escrito a
mano): no leen el archivo de datos, que no existe en GitHub Actions.
"""
import pandas as pd

from modelado.pipeline_proyecto import (
    COLUMNAS,
    CORTE,
    OBJETIVO,
    agregar_features,
    cargar_awards,
    dividir_por_fecha,
    preparacion,
)


def awards_de_prueba():
    """Cuatro awards: una beca individual, dos grants y un acuerdo cooperativo."""
    return pd.DataFrame({
        "award_key": ["G1", "G2", "G3", "G4"],
        "award_start_date": pd.to_datetime(["2015-03-01", "2019-12-31", "2020-01-01", "2023-06-15"]),
        "funder_name": ["National Science Foundation", "National Institutes of Health",
                        "National Science Foundation", "U.S. Department of Energy"],
        "funding_type": ["fellowship", "grant", "grant", "cooperative_agreement"],
        "lead_institution_type": ["education", "education", None, "facility"],
        "institutions_count": [1, 2, 1, 3],
        "has_description": [1, 0, 1, 1],
        "duration_days": [1095.75, 1826.25, 730.5, 3652.5],
        "amount_usd": [100_000.0, 1_000_000.0, 250_000.0, 10_000_000.0],
    })


def test_el_objetivo_no_esta_entre_las_columnas_del_modelo():
    # El monto (o su log) no puede entrar como variable de entrada: seria fuga
    assert OBJETIVO not in COLUMNAS
    assert "amount_usd" not in COLUMNAS
    # Tampoco lo que solo se conoce despues de otorgar el award
    assert "funded_outputs_count" not in COLUMNAS


def test_agregar_features_calcula_duracion_y_escala():
    awards = agregar_features(awards_de_prueba())
    # 730.5 dias son exactamente 2 anios, y 3652.5 son 10: se calcula a mano
    assert awards.loc[2, "duracion_anios"] == 2.0
    assert awards.loc[3, "duracion_anios"] == 10.0
    assert awards["escala_apoyo"].tolist() == ["individual", "proyecto", "proyecto", "centro"]


def test_funding_type_vacio_cae_en_proyecto():
    awards = awards_de_prueba()
    awards.loc[1, "funding_type"] = None
    assert agregar_features(awards).loc[1, "escala_apoyo"] == "proyecto"


def test_division_por_fecha_no_mezcla_el_futuro_con_el_entrenamiento():
    awards = agregar_features(awards_de_prueba())
    awards[OBJETIVO] = [5.0, 6.0, 5.4, 7.0]
    X_ent, X_prueba, y_ent, y_prueba = dividir_por_fecha(awards)
    # El award del 2019-12-31 entrena y el del 2020-01-01 (el corte) se prueba
    assert awards.loc[X_ent.index, "award_start_date"].max() < CORTE
    assert awards.loc[X_prueba.index, "award_start_date"].min() >= CORTE
    assert len(X_ent) == 2 and len(X_prueba) == 2
    assert y_prueba.tolist() == [5.4, 7.0]


def test_la_preparacion_acepta_un_funder_que_no_vio_al_entrenar():
    awards = agregar_features(awards_de_prueba())
    preparar = preparacion().fit(awards[COLUMNAS])
    nuevo = awards[COLUMNAS].iloc[[0]].copy()
    nuevo["funder_name"] = "Funder que no estaba en el entrenamiento"
    resultado = preparar.transform(nuevo)
    assert resultado.shape == (1, preparar.transform(awards[COLUMNAS]).shape[1])


def test_cargar_awards_calcula_el_log_y_descarta_los_que_no_tienen_fecha(tmp_path):
    awards = awards_de_prueba()
    awards.loc[1, "award_start_date"] = None
    ruta = tmp_path / "awards_features.csv"
    awards.to_csv(ruta, index=False)
    cargados = cargar_awards(ruta)
    assert len(cargados) == 3
    assert cargados.loc[0, OBJETIVO] == 5.0  # log10(100 000)
