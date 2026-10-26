import os

import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("figuras", exist_ok=True)
viajes = pd.read_csv("../starter/viajes_taxi.csv")

# TODO 1: quita solo los errores que el Ejercicio 1 ya confirmo (tarifa
# 999.99 y duracion negativa). No quites los demas atipicos. Imprime
# cuantas filas quedan.
limpios = viajes[(viajes["tarifa"] != 999.99) & (viajes["duracion_min"] >= 0)]
print(f"Filas antes: {len(viajes)} | despues de quitar errores: {len(limpios)}")

# TODO 2: grafico de dispersion de distancia_km (eje x) contra tarifa
# (eje y), guardado en figuras/distancia_vs_tarifa.png. Mira el grafico
# antes de seguir: busca puntos que no sigan la tendencia general y
# cuentalos con un filtro.
plt.figure()
plt.scatter(limpios["distancia_km"], limpios["tarifa"], s=5, alpha=0.4)
plt.title("Distancia contra tarifa")
plt.xlabel("Distancia (km)")
plt.ylabel("Tarifa (USD)")
plt.savefig("figuras/distancia_vs_tarifa.png")
plt.close()

# Ajuste lineal simple para medir que puntos se alejan de la tendencia
pendiente = limpios["tarifa"].cov(limpios["distancia_km"]) / limpios["distancia_km"].var()
intercepto = limpios["tarifa"].mean() - pendiente * limpios["distancia_km"].mean()
residuo = limpios["tarifa"] - (intercepto + pendiente * limpios["distancia_km"])
lejanos = limpios[residuo.abs() > 3 * residuo.std()]
print(f"Tendencia: tarifa = {intercepto:.2f} + {pendiente:.2f} * km")
print(f"Viajes a mas de 3 desviaciones de la tendencia: {len(lejanos)}")
print(lejanos[["distancia_km", "duracion_min", "tarifa", "zona_origen", "zona_destino"]].head(10))
print("Zonas de origen/destino mas comunes entre esos viajes:")
print(lejanos["zona_origen"].value_counts().head(3).to_dict(), lejanos["zona_destino"].value_counts().head(3).to_dict())

# TODO 3: propina promedio y cantidad de viajes con propina 0, por
# metodo de pago (groupby + agg).
propinas = limpios.groupby("metodo_pago", dropna=False).agg(
    viajes=("propina", "size"),
    propina_promedio=("propina", "mean"),
    propina_cero=("propina", lambda s: (s == 0).sum()),
)
print(propinas.round(2))

# TODO 4: correlacion de distancia_km, duracion_min, pasajeros y propina
# con la tarifa.
print(limpios[["distancia_km", "duracion_min", "pasajeros", "propina"]].corrwith(limpios["tarifa"]).round(3))

# TODO 5: cuantos viajes tienen pasajeros vacio y cuantos tienen 0.
print("Pasajeros vacio:", limpios["pasajeros"].isna().sum())
print("Pasajeros igual a 0:", (limpios["pasajeros"] == 0).sum())
