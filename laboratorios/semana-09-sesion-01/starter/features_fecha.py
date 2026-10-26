"""Semana 9, Sesion 1, Ejercicio 1: features de fecha y hora sobre los viajes de taxi."""
import os

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
viajes = pd.read_csv(os.path.join(AQUI, "viajes_taxi.csv"))

# Sin los errores que confirmo la exploracion de la Semana 8
viajes = viajes[(viajes["tarifa"] != 999.99) & (viajes["duracion_min"] >= 0)].copy()
print("Viajes sin errores confirmados:", len(viajes))

fecha = pd.to_datetime(viajes["fecha_hora_inicio"])
viajes["hora"] = fecha.dt.hour
viajes["dia_semana"] = fecha.dt.dayofweek          # 0 = lunes ... 6 = domingo
viajes["es_fin_de_semana"] = (viajes["dia_semana"] >= 5).astype(int)

# Hora pico: dias de semana, 7-9 h y 16-19 h (donde sube la tarifa por km, ver abajo)
viajes["es_hora_pico"] = (
    (viajes["es_fin_de_semana"] == 0) & (viajes["hora"].between(7, 9) | viajes["hora"].between(16, 19))
).astype(int)

# La hora como ciclo: 23 h y 0 h quedan juntas en el circulo
viajes["hora_sin"] = np.sin(2 * np.pi * viajes["hora"] / 24)
viajes["hora_cos"] = np.cos(2 * np.pi * viajes["hora"] / 24)

print(viajes[["fecha_hora_inicio", "hora", "dia_semana", "es_fin_de_semana", "es_hora_pico", "hora_sin", "hora_cos"]].head())

# Distancia entre la hora 23 y la hora 0, como numero y como punto del reloj
d_numero = abs(23 - 0)
d_reloj = np.hypot(np.sin(2 * np.pi * 23 / 24) - np.sin(0), np.cos(2 * np.pi * 23 / 24) - np.cos(0))
print(f"\nDistancia 23 h - 0 h como numero: {d_numero} | como punto del reloj (sin, cos): {d_reloj:.2f}")
d_12 = np.hypot(np.sin(np.pi) - np.sin(0), np.cos(np.pi) - np.cos(0))
print(f"Distancia 12 h - 0 h en el reloj: {d_12:.2f} (la mas lejana)")

# Comprueba si la hora pico aporta algo a la tarifa. La tarifa depende sobre todo de la
# distancia, asi que se compara la tarifa por km, sin los viajes de tarifa fija a JFK.
sin_jfk = viajes[(viajes["zona_origen"] != "JFK Airport") & (viajes["zona_destino"] != "JFK Airport")
                 & (viajes["distancia_km"] > 0)].copy()
sin_jfk["tarifa_por_km"] = sin_jfk["tarifa"] / sin_jfk["distancia_km"]
print("\nTarifa por km segun hora pico (sin JFK):")
print(sin_jfk.groupby("es_hora_pico")["tarifa_por_km"].agg(["count", "mean", "median"]).round(2))
print("\nTarifa por km segun fin de semana (sin JFK):")
print(sin_jfk.groupby("es_fin_de_semana")["tarifa_por_km"].agg(["count", "mean", "median"]).round(2))
print("\nCorrelacion con la tarifa (todos los viajes):")
print(viajes[["es_hora_pico", "es_fin_de_semana", "hora_sin", "hora_cos", "distancia_km", "duracion_min"]]
      .corrwith(viajes["tarifa"]).round(3))
