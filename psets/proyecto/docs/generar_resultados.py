"""Genera las dos versiones de la diapositiva de resultados de GrantMatch:
resultados_tecnico.pdf (para el equipo de datos) y resultados_ejecutivo.pdf
(para quien decide si el modelo se usa). Las dos cuentan el mismo resultado.

Desde psets/proyecto/, con servicio/modelo.joblib exportado:

    python docs/generar_resultados.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from modelado.pipeline_proyecto import COLUMNAS, OBJETIVO, cargar_awards  # noqa: E402

GRIS, AZUL, ROJO = "#9aa5b1", "#2f6690", "#d1495b"
MAE_BASE = 0.3964  # linea base: siempre la mediana (PSet 3)

modelo = joblib.load(AQUI.parent / "servicio" / "modelo.joblib")
awards = cargar_awards()
prueba = awards[awards["award_start_date"] >= "2020-01-01"].copy()
prueba["error"] = prueba[OBJETIVO] - modelo.predict(prueba[COLUMNAS])  # real - estimado, en log10
prueba["abs"] = prueba["error"].abs()
prueba["anio"] = prueba["award_start_date"].dt.year
mae = prueba["abs"].mean()
grande = prueba["amount_usd"] >= 1_000_000


def lienzo():
    figura = plt.figure(figsize=(11, 6.2))
    return figura


def texto(figura, x, y, contenido, **opciones):
    figura.text(x, y, contenido, va="top", **opciones)


# --------------------------------------------------------------- tecnica
figura = lienzo()
texto(figura, 0.05, 0.95, f"El modelo de monto tiene un MAE de {mae:.3f} en log10 (factor {10 ** mae:.2f}) en 2020-2025,"
      " pero subestima los awards de 1 M USD o más", fontsize=16, fontweight="bold", wrap=True)
eje = figura.add_axes([0.07, 0.17, 0.42, 0.55])
por_anio = prueba.groupby("anio")["abs"].mean()
eje.bar(por_anio.index.astype(str), por_anio.values, color=AZUL)
eje.axhline(MAE_BASE, color=ROJO, linestyle="--", label=f"línea base (mediana): {MAE_BASE}")
eje.set_ylabel("MAE en log10")
eje.set_title("Error por año de inicio del award", fontsize=11)
eje.legend(frameon=False, fontsize=9)
eje.spines[["top", "right"]].set_visible(False)
texto(figura, 0.55, 0.78, "Validación", fontsize=12, fontweight="bold")
texto(figura, 0.55, 0.73,
      f"- Gradient boosting (100 árboles), entrenado con awards\n  anteriores a 2020 y probado con {len(prueba):,} awards desde 2020.\n"
      f"- MAE {mae:.4f} contra 0.3964 de la línea base.\n"
      f"- Dentro de un factor 2: {(prueba['abs'] <= np.log10(2)).mean():.0%} de los awards.", fontsize=10.5)
texto(figura, 0.55, 0.48, "Limitaciones", fontsize=12, fontweight="bold")
texto(figura, 0.55, 0.43,
      f"- Sesgo en awards de 1 M USD o más: {prueba.loc[grande, 'error'].mean():+.2f} en log10\n  (se subestima casi un factor 3); en el resto {prueba.loc[~grande, 'error'].mean():+.2f}.\n"
      "- Solo se entrena con awards que informan monto en USD\n  (menos de 5 % del catálogo).\n"
      "- Monitoreo: PSI de funder y escala, umbral 0.20.", fontsize=10.5)
figura.savefig(AQUI / "resultados_tecnico.pdf")
figura.savefig(AQUI / "resultados_grafico_tecnico.png", dpi=130)
plt.close(figura)

# --------------------------------------------------------------- ejecutiva
dentro = (prueba["abs"] <= np.log10(2)).mean()
sub_grandes = (prueba.loc[grande, "error"] > np.log10(2)).mean()
figura = lienzo()
texto(figura, 0.05, 0.95, "GrantMatch estima bien el monto de la mayoría de las convocatorias,\n"
      "pero se queda corto en las más grandes", fontsize=18, fontweight="bold")
eje = figura.add_axes([0.07, 0.17, 0.42, 0.52])
valores = [dentro * 100, (1 - sub_grandes) * 100]
barras = eje.bar(["Todas las\nconvocatorias", "Convocatorias de\n1 M USD o más"],
                 [dentro * 100, (prueba.loc[grande, "abs"] <= np.log10(2)).mean() * 100], color=[AZUL, ROJO])
eje.bar_label(barras, fmt="%.0f%%", fontsize=12)
eje.set_ylim(0, 100)
eje.set_ylabel("% con estimación entre la mitad y el doble del monto real")
eje.spines[["top", "right"]].set_visible(False)
texto(figura, 0.55, 0.72, "Qué significa", fontsize=13, fontweight="bold")
texto(figura, 0.55, 0.66,
      f"- En {dentro:.0%} de las convocatorias, la estimación queda entre\n  la mitad y el doble del monto real.\n"
      f"- En las de 1 M USD o más, {sub_grandes:.0%} se estiman en menos de\n  la mitad de lo que valen.\n"
      "- El riesgo: un investigador puede descartar una convocatoria\n  grande creyendo que es pequeña.", fontsize=11.5)
texto(figura, 0.55, 0.36, "Qué recomendamos", fontsize=13, fontweight="bold")
texto(figura, 0.55, 0.30,
      "- Usar la estimación como orientación, mostrando siempre el\n  rango (de la mitad al doble).\n"
      "- No descartar una convocatoria solo por su monto estimado.\n"
      "- Vigilar el error cada año; si se duplica, se reentrena.", fontsize=11.5)
figura.savefig(AQUI / "resultados_ejecutivo.pdf")
figura.savefig(AQUI / "resultados_grafico_ejecutivo.png", dpi=130)
plt.close(figura)
print(f"MAE {mae:.4f}; dentro de factor 2: {dentro:.1%}; grandes subestimados mas de factor 2: {sub_grandes:.1%}")
print("Generados: resultados_tecnico.pdf y resultados_ejecutivo.pdf")
