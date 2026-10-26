"""Ejercicio 3: EDA de la OBT de GrantMatch (Subvenciones con Ruta).

Datos: muestra de OBT.OBT_AWARD_WORK (Snowflake), una fila por (award, work) = una
publicacion financiada por un award. Ver ../datos_proyecto/exportar_muestra.sql.

Uso (desde esta carpeta):
    python3 explorar_proyecto.py [ruta_al_csv]
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")  # solo guarda archivos, no abre ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("figuras", exist_ok=True)

RUTA = sys.argv[1] if len(sys.argv) > 1 else "../datos_proyecto/obt_muestra.csv"
datos = pd.read_csv(RUTA)

# Variable que el modelo de dinero/prioridad necesita estimar: monto del award en USD.
# (La etiqueta `label` vale 1 en todas las filas: la OBT solo tiene pares positivos.)
OBJETIVO = "amount_usd"


def guardar(nombre):
    plt.tight_layout()
    plt.savefig(f"figuras/{nombre}.png", dpi=110)
    plt.close()


# El monto es un atributo del AWARD, pero la OBT repite el award una vez por publicacion que
# financio. Para describir el monto se usa una fila por award (si no, un award con 966
# publicaciones pesaria 966 veces).
awards = datos.drop_duplicates("award_key")

# ------------------------------------------------------------------ Paso 1: resumen
print("=== PASO 1: RESUMEN ===")
print("Filas y columnas:", datos.shape)
print("\nTipos:\n", datos.dtypes)
faltantes = datos.isna().sum()
pct = (faltantes / len(datos) * 100).round(2)
print("\nFaltantes por columna (n, %):")
print(pd.DataFrame({"n": faltantes, "pct": pct}).query("n > 0").sort_values("n", ascending=False))
print("\nPares (award_key, work_key) duplicados:", datos.duplicated(["award_key", "work_key"]).sum())
print("Valores de label:", datos["label"].unique())
print("\nDescribe numerico:\n", datos.select_dtypes("number").describe().round(2).T)

plt.figure(figsize=(8, 6))
pct[pct > 0].sort_values().plot.barh()
plt.xlabel("% de filas vacias")
plt.title("Faltantes por columna")
guardar("faltantes")

# ------------------------------------------------------------------ Paso 2: objetivo
print("\n=== PASO 2: DISTRIBUCION DE", OBJETIVO, "===")
y = awards[OBJETIVO].dropna()
print(f"{OBJETIVO}: {len(y)} awards con valor de {len(awards)} ({len(y) / len(awards):.1%}); a nivel de pares: {datos[OBJETIVO].notna().mean():.1%}")
print(y.describe().round(2))

fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
ejes[0].hist(y, bins=50)
ejes[0].set_title(f"{OBJETIVO} (escala lineal)")
ejes[1].hist(np.log10(y[y > 0]), bins=50)
ejes[1].set_title(f"log10({OBJETIVO})")
guardar("distribucion_objetivo")

fig, ejes = plt.subplots(1, 2, figsize=(10, 4))
ejes[0].boxplot(y, vert=False)
ejes[0].set_title(f"Boxplot {OBJETIVO}")
ejes[1].boxplot(np.log10(y[y > 0]), vert=False)
ejes[1].set_title(f"Boxplot log10({OBJETIVO})")
guardar("boxplot_objetivo")

# ------------------------------------------------------------------ Paso 3: atipicos (IQR)
print("\n=== PASO 3: ATIPICOS (IQR) ===")
q1, q3 = y.quantile(0.25), y.quantile(0.75)
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
fuera = awards[(awards[OBJETIVO] < lo) | (awards[OBJETIVO] > hi)]
print(f"IQR: Q1={q1:,.0f} Q3={q3:,.0f} limites=({lo:,.0f}, {hi:,.0f})")
print(f"Atipicos de {OBJETIVO}: {len(fuera)} awards ({len(fuera) / len(y):.1%} de los que tienen monto)")
print(f"Mediana {y.median():,.0f} vs promedio {y.mean():,.0f} | asimetria {y.skew():.1f} (en log10: {np.log10(y[y > 0]).skew():.2f})")
print("Montos <= USD 1000:", (y <= 1000).sum(), "| <= USD 10:", (y <= 10).sum())
print(fuera.sort_values(OBJETIVO, ascending=False)[["funder_name", "currency", OBJETIVO, "duration_days"]].head(10))
print(f"Awards con monto >= USD 1 000 M: {(y >= 1e9).sum()}")

# ------------------------------------------------------------------ Paso 4: relaciones
print("\n=== PASO 4: RELACIONES CON", OBJETIVO, "===")
val = awards[awards[OBJETIVO].between(1, 1e9, inclusive="left")]  # una fila por award, sin montos inverosimiles
val_pares = datos[datos[OBJETIVO].between(1, 1e9, inclusive="left")]

# 4a. dispersion duracion vs monto
d = val[val["duration_days"] > 0]
plt.figure(figsize=(7, 5))
plt.scatter(d["duration_days"], d[OBJETIVO], s=4, alpha=0.3)
plt.yscale("log")
plt.xlabel("duration_days")
plt.ylabel(f"{OBJETIVO} (log)")
plt.title("Duracion del award vs monto")
guardar("scatter_duracion_monto")
print("Correlacion Spearman duracion-monto:", round(d["duration_days"].corr(d[OBJETIVO], method="spearman"), 3))

# 4b. dispersion citas vs monto
c = val_pares[val_pares["cited_by_count"] > 0]  # citas es de la publicacion: nivel pares
plt.figure(figsize=(7, 5))
plt.scatter(c["cited_by_count"], c[OBJETIVO], s=4, alpha=0.3)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("cited_by_count (log)")
plt.ylabel(f"{OBJETIVO} (log)")
plt.title("Citas de la publicacion vs monto del award")
guardar("scatter_citas_monto")
print("Correlacion Spearman citas-monto:", round(c["cited_by_count"].corr(c[OBJETIVO], method="spearman"), 3))

# 4c. monto mediano por funder (top 10 por numero de pares)
top = val["funder_name"].value_counts().head(10).index
por_funder = val[val["funder_name"].isin(top)].groupby("funder_name")[OBJETIVO].agg(["count", "median", "mean"])
print("\nMonto por funder (top 10 por pares):\n", por_funder.sort_values("count", ascending=False).round(0))
plt.figure(figsize=(9, 5))
val[val["funder_name"].isin(top)].boxplot(column=OBJETIVO, by="funder_name", vert=False, showfliers=False)
plt.suptitle("")
plt.title(f"{OBJETIVO} por funder (top 10, sin extremos)")
plt.xscale("log")
guardar("boxplot_monto_por_funder")

# 4d. monto por dominio del award
por_dom = val.groupby("award_domain_name")[OBJETIVO].agg(["count", "median"]).sort_values("count", ascending=False)
print("\nMonto por dominio:\n", por_dom.round(0))

# 4e. matriz de correlacion (Spearman, robusta a colas largas)
num = ["amount_usd", "duration_days", "funded_outputs_count", "institutions_count", "cited_by_count",
       "fwci", "authors_count", "linked_authors_count", "publication_year", "award_start_year"]
corr = val_pares[[c for c in num if c in val_pares]].corr(method="spearman")
print("\nCorrelacion Spearman:\n", corr.round(2))
plt.figure(figsize=(8, 7))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
plt.yticks(range(len(corr)), corr.columns)
plt.colorbar()
plt.title("Correlacion (Spearman)")
guardar("correlacion")

# ------------------------------------------------------------------ Paso 5: hallazgos
print("\n=== PASO 5: CONSULTAS PARA HALLAZGOS ===")
print("-- H1: monto disponible y moneda")
print("Awards sin monto:", awards[OBJETIVO].isna().sum(), f"({awards[OBJETIVO].isna().mean():.1%})")
print("Con monto en moneda != USD (amount_usd queda NULL):",
      (awards["amount"].notna() & awards["currency"].ne("USD") & awards[OBJETIVO].isna()).sum())
print(awards["currency"].value_counts(dropna=False).head(6))
print("Faltante de monto por funder (top 8 funders):")
f8 = awards["funder_name"].value_counts().head(8).index
print(awards[awards["funder_name"].isin(f8)].groupby("funder_name")[OBJETIVO].apply(lambda s: round(s.isna().mean() * 100, 1)))

print("\n-- H2: texto del award")
print("Pares sin descripcion de award:", (~datos["has_description"].astype(bool)).sum(),
      f"({(~datos['has_description'].astype(bool)).mean():.1%})")
print("Pares sin abstract de la publicacion:", (~datos["has_abstract"].astype(bool)).sum(),
      f"({(~datos['has_abstract'].astype(bool)).mean():.1%})")

print("\n-- H3: repeticion del award (el monto se repite en cada publicacion)")
por_award = datos.groupby("award_key").size()
print("Awards distintos:", por_award.shape[0], "| pares por award: mediana", por_award.median(), "max", por_award.max())
print(f"Awards con 1 sola publicacion: {(por_award == 1).mean():.1%} | awards con >10 publicaciones: {(por_award > 10).sum()} que suman {por_award[por_award > 10].sum() / len(datos):.1%} de los pares")
print("Top 5 awards con mas pares:\n", por_award.sort_values(ascending=False).head(5))

print("\n-- Otros chequeos de validez")
print("duration_days <= 0:", (datos["duration_days"] <= 0).sum(), "| fechas inconsistentes:", datos["has_inconsistent_dates"].sum())
print("is_amount_invalid:", datos["is_amount_invalid"].sum(), "| publicaciones retractadas:", datos["is_retracted"].sum())
print("Rango publication_year:", datos["publication_year"].min(), "-", datos["publication_year"].max())
print("cited_by_count: mediana", datos["cited_by_count"].median(), "| p99", datos["cited_by_count"].quantile(0.99),
      "| max", datos["cited_by_count"].max())

fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
datos["publication_year"].dropna().astype(int).value_counts().sort_index().plot.bar(ax=ejes[0])
ejes[0].set_title("Publicaciones por anio")
ejes[0].tick_params(axis="x", labelsize=6)
datos["award_start_year"].dropna().astype(int).value_counts().sort_index().plot.bar(ax=ejes[1])
ejes[1].set_title("Awards por anio de inicio")
ejes[1].tick_params(axis="x", labelsize=6)
guardar("anios")

print("\nFiguras guardadas en ./figuras")
