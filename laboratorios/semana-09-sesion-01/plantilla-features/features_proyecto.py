import numpy as np
import pandas as pd

# OBT de GrantMatch exportada de Snowflake (Semana 8, Ejercicio 3). Una fila por (award, publicacion).
datos = pd.read_csv("../../semana-08-sesion-02/datos_proyecto/obt_award_work_full.csv")

# Momento de la prediccion: un funder acaba de otorgar un award y queremos estimar su MONTO
# (util para los funders que no lo publican: el 95 % de los awards de la OBT no trae monto).
# En ese instante se conoce: funder, tipo de instrumento, fechas de inicio y fin, institucion,
# tema. NO existe todavia: las publicaciones que financiara (funded_outputs_count, citas, ...).
OBJETIVO = "log_amount_usd"

# La OBT repite el award una vez por publicacion: el monto se modela con UNA fila por award,
# solo con awards que informan monto en USD. Se descartan 2 montos de 1 USD o menos (captura).
awards = datos.drop_duplicates("award_key")
awards = awards[awards["amount_usd"] > 1].copy()
print(f"Awards con monto en USD: {len(awards)} (de {datos['award_key'].nunique()} awards)")

# Hallazgo 2 de la Semana 8: el monto tiene cola larguisima (promedio 3,9 M vs mediana 0,5 M;
# asimetria 26). Se predice en escala log10.
awards[OBJETIVO] = np.log10(awards["amount_usd"])

# Feature 1: duracion del award en anios (fechas de inicio y fin se conocen al otorgarlo).
awards["duracion_anios"] = awards["duration_days"] / 365.25

# Feature 2: escala del instrumento. Conocimiento del dominio: una beca individual, un proyecto
# de investigacion y un acuerdo cooperativo/programa (que financia un centro) no cuestan lo mismo.
ESCALA = {
    "fellowship": "individual", "career_development": "individual", "training": "individual",
    "cooperative_agreement": "centro", "program": "centro", "contract": "centro",
}
awards["escala_apoyo"] = awards["funding_type"].map(ESCALA).fillna("proyecto")

# Evidencia
print("\nCorrelacion de duracion_anios con log10(monto):")
print(awards[["duracion_anios", OBJETIVO]].corr().round(3))
print(f"Awards sin duracion: {awards['duracion_anios'].isna().sum()} ({awards['duracion_anios'].isna().mean():.1%})")

print("\nlog10(monto) promedio por escala_apoyo (y monto mediano en USD):")
res = awards.groupby("escala_apoyo")[OBJETIVO].agg(["count", "mean", "median"])
res["mediana_usd"] = (10 ** res["median"]).round(0)
print(res.round(2))

# Contraste: funded_outputs_count parece muy predictiva, pero es FUGA (se conoce despues).
print("\nSpearman funded_outputs_count vs log10(monto):",
      round(awards["funded_outputs_count"].corr(awards[OBJETIVO], method="spearman"), 3), "<- no se usa")

print(awards[["award_key", "funder_name", "funding_type", "duracion_anios", "escala_apoyo", OBJETIVO]].head())
COLUMNAS = ["award_key", "award_start_date", "funder_name", "funding_type", "lead_institution_type",
            "institutions_count", "has_description", "duration_days", "duracion_anios", "escala_apoyo", "amount_usd", OBJETIVO]
awards[COLUMNAS].to_csv("awards_features.csv", index=False)  # insumo de la Semana 9, Sesion 2
print(f"\nawards_features.csv: {awards.shape[0]} filas, {len(COLUMNAS)} columnas")
