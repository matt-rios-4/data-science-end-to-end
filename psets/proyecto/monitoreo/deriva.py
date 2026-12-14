"""El monitor de deriva de datos del servicio de GrantMatch.

Guarda los ultimos `ventana` awards que recibio /predecir y compara la
distribucion de dos features categoricas, funder_name y escala_apoyo, con la
del entrenamiento (referencia_deriva.json, que deja simular_deriva.py), con el
PSI. Solo usa numpy: el contenedor no necesita pandas para esto.

El PSI de una casilla es (actual - referencia) * ln(actual / referencia); el
total es la suma de todas las casillas. Vale 0 si las dos distribuciones son
iguales y crece cuanto mas se separan.
"""

import numpy as np

MINIMO = 0.0001                       # proporcion minima: evita ln(0)
OTROS = "otros"                       # lo que no esta en las categorias de referencia
FEATURES_MONITOREADAS = ["funder_name", "escala_apoyo"]


def agrupar(valores, categorias):
    """Cada valor que no esta en `categorias` pasa a la categoria "otros"."""
    return [valor if valor in categorias else OTROS for valor in valores]


def proporciones(valores, categorias):
    """Proporcion de los valores en cada categoria, en el orden de
    `categorias`. Sin valores, todo ceros."""
    if len(valores) == 0:
        return np.zeros(len(categorias))
    valores = agrupar(valores, categorias)
    conteo = np.array([valores.count(categoria) for categoria in categorias])
    return conteo / len(valores)


def psi(referencia, actual):
    """El PSI entre dos listas de proporciones."""
    referencia = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    actual = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((actual - referencia) * np.log(actual / referencia)))


class MonitorDeDeriva:
    def __init__(self, referencia, ventana=40, umbral=0.30):
        self.referencia = referencia
        self.ventana = ventana
        self.umbral = umbral
        self.valores = {feature: [] for feature in FEATURES_MONITOREADAS}

    def registrar(self, award):
        """Agrega un award (algo con funder_name y escala_apoyo) y deja solo
        los ultimos `ventana`."""
        for feature, lista in self.valores.items():
            lista.append(award[feature])
            del lista[:-self.ventana]

    def estado(self):
        """El resumen que devuelve /deriva: awards en la ventana, el PSI de
        cada feature, el umbral y si hay alerta (ventana llena y algun PSI
        sobre el umbral)."""
        en_ventana = len(self.valores["funder_name"])
        if en_ventana == 0:
            return {"awards_en_ventana": 0, "psi": {}, "umbral": self.umbral, "alerta": False}
        psis = {}
        for feature, lista in self.valores.items():
            referencia = self.referencia[feature]
            psis[feature] = psi(referencia["proporciones"], proporciones(lista, referencia["categorias"]))
        llena = en_ventana >= self.ventana
        return {
            "awards_en_ventana": en_ventana,
            "psi": {feature: round(valor, 4) for feature, valor in psis.items()},
            "umbral": self.umbral,
            "alerta": bool(llena and max(psis.values()) > self.umbral),
        }
