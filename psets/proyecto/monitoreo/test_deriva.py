"""Pruebas de monitoreo/deriva.py. Desde la raiz del repositorio:

    pytest psets/proyecto -v
"""
import numpy as np

from monitoreo.deriva import MonitorDeDeriva, proporciones, psi

REFERENCIA = {
    "funder_name": {"categorias": ["NSF", "NIH", "otros"], "proporciones": [0.5, 0.3, 0.2]},
    "escala_apoyo": {"categorias": ["proyecto", "otros"], "proporciones": [0.8, 0.2]},
}


def test_psi_de_dos_distribuciones_iguales_es_cero():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0.0


def test_psi_con_valores_conocidos():
    assert abs(psi([0.5, 0.5], [0.9, 0.1]) - 0.8789) < 0.001
    assert abs(psi([0.5, 0.5], [1.0, 0.0]) - 4.6043) < 0.001  # la casilla vacia vale 0.0001


def test_proporciones_manda_lo_desconocido_a_otros():
    categorias = ["a", "b", "otros"]
    assert np.allclose(proporciones(["a", "b", "a", "z"], categorias), [0.5, 0.25, 0.25])
    assert np.allclose(proporciones([], categorias), [0, 0, 0])


def test_monitor_con_la_ventana_vacia():
    assert MonitorDeDeriva(REFERENCIA, ventana=4).estado() == {
        "awards_en_ventana": 0, "psi": {}, "umbral": 0.30, "alerta": False}


def test_monitor_solo_alerta_con_la_ventana_llena():
    monitor = MonitorDeDeriva(REFERENCIA, ventana=4, umbral=0.30)
    for _ in range(3):
        monitor.registrar({"funder_name": "NIH", "escala_apoyo": "centro"})
    assert monitor.estado()["alerta"] is False  # el PSI ya es alto, pero faltan awards
    monitor.registrar({"funder_name": "NIH", "escala_apoyo": "centro"})
    estado = monitor.estado()
    assert estado["awards_en_ventana"] == 4 and estado["alerta"] is True


def test_monitor_guarda_solo_los_ultimos_awards():
    monitor = MonitorDeDeriva(REFERENCIA, ventana=2)
    for funder in ["NSF", "NIH", "otros"]:
        monitor.registrar({"funder_name": funder, "escala_apoyo": "proyecto"})
    assert monitor.valores["funder_name"] == ["NIH", "otros"]
