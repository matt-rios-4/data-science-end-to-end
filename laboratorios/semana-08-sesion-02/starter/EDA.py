import pandas as pd
import os 
import matplotlib.pyplot as plt 

# Rutas relativas a este archivo: funciona igual local (cd starter) y en Docker (/app/starter)
AQUI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(AQUI, "figures")
os.makedirs(FIG, exist_ok=True)

data=pd.read_csv(os.path.join(AQUI, "viajes_taxi.csv"))

print("Analisis de datos exploratorios")

data.info()

print(data.dtypes)
print(data.isna().sum())
print(data.duplicated().sum())

print(data.describe())

# Sospechosos que se ven en describe(): tarifa maxima y duracion minima
print("Viajes con tarifa 999.99:", (data["tarifa"] == 999.99).sum())
print("Viajes con duracion negativa:", (data["duracion_min"] < 0).sum())

plt.figure()
plt.hist(data["tarifa"], bins=50)
plt.title("Distribución de la tarifa")
plt.xlabel("USD")
plt.ylabel("Frecuencia")
plt.savefig(FIG + "/hist_tarifa.png")
plt.close()


plt.figure()
plt.boxplot(data["tarifa"])
plt.title("Boxplot de la tarifa")
plt.savefig(FIG + "/boxplot_tarifa.png")
plt.close()


#Extraccion de valores atipicos
q1=data["tarifa"].quantile(0.25)
q3=data["tarifa"].quantile(0.75)
iqr=q3-q1
lower_bound=q1-1.5*iqr
upper_bound=q3+1.5*iqr

atipicos = data.query(f"tarifa < {lower_bound} or tarifa > {upper_bound}")
print(f"Atipicos de tarifa segun IQR: {len(atipicos)}")
print(atipicos)

plt.figure()
plt.scatter(data["tarifa"], data["distancia_km"])
plt.title("Relación entre tarifa y distancia")
plt.xlabel("Tarifa (USD)")
plt.ylabel("Distancia (km)")
plt.savefig(FIG + "/scatter_tarifa_distancia.png")
plt.close()

print(data.corr(numeric_only=True))