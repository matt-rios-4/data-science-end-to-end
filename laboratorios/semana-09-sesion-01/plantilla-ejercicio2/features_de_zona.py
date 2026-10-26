import pandas as pd

viajes = pd.read_csv("../starter/viajes_taxi.csv")
viajes = viajes[(viajes["tarifa"] != 999.99) & (viajes["duracion_min"] >= 0)].copy()

ZONAS_MANHATTAN = ["Midtown", "Upper East Side", "Upper West Side", "Lower Manhattan", "Harlem"]

# TODO 1: crea la columna es_tarifa_fija (1 o 0): vale 1 cuando el viaje
# va de JFK Airport a una zona de Manhattan, o de una zona de Manhattan a
# JFK Airport. Imprime cuantos viajes la tienen en 1, y la tarifa minima
# y maxima de esos viajes.
desde_jfk = (viajes["zona_origen"] == "JFK Airport") & viajes["zona_destino"].isin(ZONAS_MANHATTAN)
hacia_jfk = viajes["zona_origen"].isin(ZONAS_MANHATTAN) & (viajes["zona_destino"] == "JFK Airport")
viajes["es_tarifa_fija"] = (desde_jfk | hacia_jfk).astype(int)
fijos = viajes[viajes["es_tarifa_fija"] == 1]
print("Viajes con es_tarifa_fija = 1:", len(fijos))
print("Tarifa minima y maxima de esos viajes:", fijos["tarifa"].min(), fijos["tarifa"].max())
print("Tarifa promedio del resto:", round(viajes.loc[viajes["es_tarifa_fija"] == 0, "tarifa"].mean(), 2))

# TODO 2: codifica zona_origen con one-hot (pd.get_dummies), con el
# prefijo "origen" y dtype=int. Imprime los nombres de las columnas
# nuevas.
onehot = pd.get_dummies(viajes["zona_origen"], prefix="origen", dtype=int)
print("\nColumnas one-hot:", list(onehot.columns), f"({onehot.shape[1]} columnas)")

# TODO 3: codifica zona_origen de forma ordinal: un numero entero por
# zona, en orden alfabetico, en una columna origen_ordinal.
zonas_ordenadas = sorted(viajes["zona_origen"].unique())
viajes["origen_ordinal"] = viajes["zona_origen"].map({z: i for i, z in enumerate(zonas_ordenadas)})
print("\nCodificacion ordinal (1 columna):", {z: i for i, z in enumerate(zonas_ordenadas)})
print(f"El orden es alfabetico: para un modelo lineal, {zonas_ordenadas[0]}(0) y {zonas_ordenadas[1]}(1) estarian 'cerca' y {zonas_ordenadas[0]} y",
      zonas_ordenadas[-1], f"({len(zonas_ordenadas) - 1}) 'lejos', sin que eso signifique nada.")

# TODO 4: para cada columna original del dataset, decide si existe en el
# momento en que alguien pide el taxi (antes del viaje) e imprime la
# decision.
DISPONIBLE = {
    "id_viaje": (False, "identificador, no aporta; no se usa"),
    "fecha_hora_inicio": (True, "se sabe al pedir el taxi"),
    "zona_origen": (True, "el pasajero la indica al pedir"),
    "zona_destino": (True, "el pasajero la indica al pedir"),
    "distancia_km": (True, "estimada por ruta al pedir (la real solo al terminar)"),
    "duracion_min": (False, "solo se conoce al terminar el viaje: fuga de informacion"),
    "pasajeros": (True, "se declara al pedir"),
    "metodo_pago": (True, "se elige al pedir o antes de pagar; se asume disponible"),
    "tarifa": (False, "es el OBJETIVO"),
    "propina": (False, "se da al terminar el viaje: fuga de informacion"),
}
print("\nDisponible al pedir el taxi?")
for col in viajes.columns:
    if col in DISPONIBLE:
        ok, motivo = DISPONIBLE[col]
        print(f"  {col:20s} {'SI' if ok else 'NO'}  ({motivo})")
