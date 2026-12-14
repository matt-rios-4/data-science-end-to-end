# GrantMatch

GrantMatch ayuda a investigadores a encontrar convocatorias de financiamiento que valga la pena leer y postular. Muchos awards y convocatorias no informan su monto, y sin él el investigador puede descartar una convocatoria grande creyendo que es chica. El modelo estima el monto en USD de un award (predice `log10(monto)`) a partir de su duración, su funder, su escala de apoyo y sus instituciones.

**Métrica de éxito:** que la estimación quede entre la mitad y el doble del monto real (hoy, el 65 % de los awards de prueba), y que el error medio no pase de un factor de 2 (MAE de 0.30 en log10).

## Datos

| Fuente | Qué contiene | Cómo se obtiene | Dónde queda |
|---|---|---|---|
| Tabla `OBT_AWARD_WORK` del warehouse del curso (awards de financiamiento de investigación unidos con las publicaciones que financiaron; fuente original: OpenAlex) | Una fila por award y publicación, con funder, país, tipo de apoyo, institución líder, fechas, monto en USD (`amount_usd`, que falta en más del 90 % de los awards), duración y conteos | Se exporta de la OBT con `laboratorios/semana-08-sesion-02/datos_proyecto/exportar_muestra.py` (o `exportar_muestra.sql` en un worksheet), que lee las credenciales del `.env` del equipo | `laboratorios/semana-08-sesion-02/datos_proyecto/obt_award_work_full.csv` (no se sube al repositorio por su tamaño) |

Los datos crudos no están en el repositorio. Para regenerarlos desde cero: tener el `.env` con las credenciales del warehouse, correr `python exportar_muestra.py` desde `laboratorios/semana-08-sesion-02/datos_proyecto/` y luego ejecutar `laboratorios/semana-09-sesion-01/plantilla-features/features_proyecto.ipynb`, que deja `awards_features.csv` (un award por fila, con `duracion_anios`, `escala_apoyo` y `log_amount_usd`) y es lo único que usa el modelado. El archivo `awards_features.csv` de esa carpeta sí está en el repositorio (9 612 awards con monto), así que el modelado y las pruebas corren sin acceso al warehouse.

## Cómo correr el pipeline de datos

El pipeline de ingesta, calidad y warehouse (flow de Kestra, limpieza, carga a DuckDB y modelado con dbt) se construyó en las semanas 3 a 7 con los laboratorios de esas semanas, que llevan sus propios comandos (`laboratorios/semana-04-sesion-01/` a `semana-07-sesion-01/`). Para este proyecto, el punto de partida del modelado es la tabla `OBT_AWARD_WORK` ya cargada en el warehouse del curso. Los pasos que importan para reproducir el resto, en orden y desde la raíz del repositorio:

1. `python laboratorios/semana-08-sesion-02/datos_proyecto/exportar_muestra.py`: exporta la OBT a `obt_award_work_full.csv`.
2. Ejecutar `laboratorios/semana-08-sesion-02/plantilla-eda/explorar_proyecto.ipynb`: el análisis exploratorio (el monto falta en más del 90 % de los awards; hay varias filas por award).
3. Ejecutar `laboratorios/semana-09-sesion-01/plantilla-features/features_proyecto.ipynb`: deja `awards_features.csv`.

Para este proyecto basta con procesamiento por lotes (sin streaming): el monto de un award se estima una vez al día, y ninguna decisión mejora si se estima en el momento (ver `docs/despliegue.md`).

## Cómo entrenar y evaluar el modelo

El modelo estima el monto en USD de un award (se predice `log10(monto)`). Todo el código está en `modelado/` y se corre desde esa carpeta; la preparación de los datos y la división (por fecha, entrenamiento antes de 2020 y prueba desde 2020) están en `pipeline_proyecto.py`, y los notebooks la importan.

| Orden | Notebook | Qué hace | Qué deja |
|---|---|---|---|
| 1 | `modelos_proyecto.ipynb` | Línea base, regresión lineal (con y sin Ridge) y ensamblajes | `resultados_proyecto.csv` |
| 2 | `comparar_proyecto.ipynb` | Compara el mejor ensamblaje con una red neuronal y con un LLM | `comparacion_proyecto.csv` |
| 3 | `experimentos_proyecto.ipynb` | Registra cada modelo en MLflow y marca el final | `corridas_proyecto.csv` |

El notebook 3 necesita el servidor de MLflow levantado (`bash .devcontainer/mlflow-server.sh`, puerto 5050). Los datos son `awards_features.csv`, que sale de `laboratorios/semana-09-sesion-01/plantilla-features/features_proyecto.py`; el pipeline lo busca en `data/processed/` y, si no está ahí, en esa carpeta.

## Modelo final

Gradient boosting (`GradientBoostingRegressor(random_state=42)`), corrida `1487b963b9c6419189ecf8e5e4307a4b` del experimento `grantmatch` en MLflow. Su error absoluto medio en prueba es 0.2947 en log10 (equivocarse por un factor de 1.97), contra 0.3964 de la línea base (factor 2.49). Queda casi empatado con el bosque con `min_samples_leaf=5` (0.2952) y con la red neuronal (0.2971); se eligió por tener el menor error, no sobreajustarse y poder explicarse. La tabla completa está en `modelado/corridas_proyecto.csv`.

## Cómo correr el servicio

El servicio estima el monto de un award con FastAPI. Calcula las features con las mismas funciones de `modelado/pipeline_proyecto.py` (importadas, no copiadas) y se sirve **por lotes**: un job nocturno le manda los awards nuevos (ver `docs/despliegue.md`).

**Versión del modelo.** El modelo vive en el registro de MLflow como `grantmatch-monto`; el servicio sirve la versión con el alias `produccion`. Todos los comandos se corren desde `psets/proyecto/`, con el servidor de MLflow levantado (`bash .devcontainer/mlflow-server.sh`, puerto 5050).

```
python -m servicio.registrar_modelo        # entrena y registra una version nueva (gradient boosting, 100 arboles)
python -m servicio.promover 1              # pone el alias "produccion" en la version 1
python servicio/exportar_modelo.py         # baja esa version a servicio/modelo.joblib y servicio/modelo_version.txt
python -m monitoreo.simular_deriva         # deja monitoreo/referencia_deriva.json (ya esta en el repositorio)
docker build -f servicio/Dockerfile -t grantmatch-servicio .
docker run --rm -p 8000:8000 grantmatch-servicio
```

Exporta el modelo con las librerías del curso (`requirements.txt`, las del Codespace): el contenedor instala las mismas versiones de scikit-learn, y un `.joblib` guardado con otra versión no se carga. La documentación interactiva queda en `http://localhost:8000/docs`. Para volver a una versión anterior, ver "Versionado y registro" en `docs/despliegue.md`.

**Ejemplo de petición** (los campos `funder_name`, `fecha_inicio` y `fecha_fin` son obligatorios; sin alguno, el servicio responde 422):

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{
  "award_key": "G-001",
  "funder_name": "National Science Foundation",
  "funding_type": "grant",
  "lead_institution_type": "education",
  "institutions_count": 2,
  "has_description": true,
  "fecha_inicio": "2026-01-01",
  "fecha_fin": "2029-01-01"
}'
```

Respuesta (los números cambian con la versión del modelo):

```
{
  "id_prediccion": "c9ad0862f4bf4b208dbb53fa610f9513",
  "monto_estimado_usd": 296687,
  "log10_monto": 5.4723,
  "rango_factor_2_usd": [148343, 593373],
  "version_modelo": "1"
}
```

Otras rutas: `GET /salud` (estado y versión), `GET /metricas` (latencia p50 y p95 y errores) y `GET /deriva` (PSI de los últimos 100 awards y alerta si pasa 0.20).

## Monitoreo y pruebas

- `python -m monitoreo.simular_deriva`, `python -m monitoreo.simular_lote` y `python -m monitoreo.desempeno`: la simulación de deriva, la simulación de un lote con montos publicados tarde y el desempeño por año. Los resultados están en `docs/monitoreo.md`.
- `docs/criterio_retirada.md`: cuándo se ajusta o se apaga el modelo. `docs/resultados_tecnico.pdf` y `docs/resultados_ejecutivo.pdf`: las dos versiones de la diapositiva de resultados (se regeneran con `python docs/generar_resultados.py`).
- Pruebas (del pipeline, del servicio y del monitoreo; no necesitan el modelo exportado), desde la raíz del repositorio: `pytest psets/proyecto -v`.
