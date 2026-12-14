# Despliegue del modelo de monto: por lotes

**Decisión:** el modelo de monto de GrantMatch se sirve **por lotes**. Cada noche, después de la ingesta y de dbt, un job manda al servicio (`servicio/api.py`) los awards nuevos que no informan monto y guarda la estimación en una tabla del warehouse. El recomendador y la interfaz leen esa tabla; nadie espera a que el modelo responda.

## Qué decisión habilita y cuánto puede esperar

- **Decisión:** el investigador decide si una convocatoria vale la pena leerla y postular. El monto estimado aparece junto a la recomendación para que no descarte una convocatoria grande creyendo que es chica.
- **Quién la usa:** el investigador, a través de las recomendaciones de GrantMatch, y el propio recomendador, que puede ordenar o filtrar por monto.
- **Cuánto puede esperar:** **24 horas.** Una convocatoria tarda semanas en cerrar y los datos de OpenAlex se actualizan con días de retraso: que el monto aparezca al día siguiente de que entra el award no cambia ninguna decisión. Mostrarlo después es leer una fila ya calculada, en milisegundos.

## Cuántos casos hay y si se conocen de antemano

Se conocen todos antes de predecir: son los awards que ya están en la OBT. Ninguno aparece recién cuando el usuario pide la recomendación. En el archivo de modelado hay 9 564 awards con monto; los que no lo informan son la gran mayoría del catálogo (más de 90 %) y son los que se estiman. El lote completo cabe en la ventana nocturna: el servicio contestó 600 estimaciones en la simulación con una latencia p95 de unos 10 ms.

## Qué datos necesitan las features y si están disponibles

| Feature | De dónde sale | ¿Disponible al predecir? |
|---|---|---|
| `duracion_anios` | fechas de inicio y fin del award | Sí, se conocen al otorgarlo |
| `escala_apoyo` | `funding_type` | Sí, viene en el award |
| `funder_name`, `funding_type`, `lead_institution_type` | el award | Sí |
| `institutions_count` | instituciones del award | Sí, aunque puede faltar (la preparación lo imputa) |
| `has_description` | si el award trae descripción | Sí |

Ninguna depende de lo que haga el usuario en ese momento, así que nada obliga a predecir en línea.

## Qué se pierde con el patrón descartado (en línea)

- **Por usar lotes se pierde frescura:** un award que entra hoy no tiene monto hasta la corrida de mañana. Para convocatorias que duran semanas no importa; si importara, el job se puede correr después de cada ingesta.
- **Lo que costaría servirlo en línea:** un servicio siempre levantado, con latencia y caídas que vigilar, y el riesgo de que la recomendación falle si no responde. Además se recalcularía una estimación que no cambia mientras el modelo no cambie.
- **Cuándo cambiaría la decisión:** si GrantMatch dejara que un usuario cargue su propia convocatoria (un award que no está en el warehouse) y quisiera ver el monto en ese momento. Entonces haría falta el patrón en línea, con una respuesta en menos de unos 500 ms. El servicio ya está construido para eso: el lote usa la misma API.

## Versionado y registro

- **Nombre en el registro:** `grantmatch-monto`, en el registro de modelos de MLflow (`127.0.0.1:5050`, pestaña **Models**). Cada corrida de `python -m servicio.registrar_modelo [n_arboles]` entrena el gradient boosting, guarda sus métricas en el experimento `grantmatch-registro` y crea una versión nueva; ninguna reemplaza a otra.
- **En producción:** la versión con el alias `produccion` es el gradient boosting con 100 árboles, el modelo final del PSet 3, con **MAE de 0.2947 en log10** sobre los awards desde 2020 (el monto se equivoca en promedio por un factor de 1.97, contra 2.49 de la línea base). La versión 2 (50 árboles, MAE 0.2974) quedó registrada y sin alias.
- **Criterio para mover el alias:** una versión nueva pasa a `produccion` solo si baja el MAE en log10 sobre el mismo corte por fecha (prueba desde 2020-01-01) y con la misma huella de datos, o si la huella cambió porque llegaron datos nuevos y el MAE no empeora. Como el error caro es subestimar una convocatoria grande, también se revisa que no aumente el sesgo en los awards de 1 M USD o más. Lo decide el equipo del proyecto; la decisión queda en el registro (qué versión tiene el alias) y en el criterio escrito aquí.
- **Cómo sabe el contenedor qué versión sirve:** `servicio/exportar_modelo.py` baja la versión con el alias `produccion` a `servicio/modelo.joblib` y escribe su número en `servicio/modelo_version.txt`. La imagen copia los dos archivos, así que el contenedor no necesita llegar a MLflow. `/salud` y cada respuesta de `/predecir` devuelven `version_modelo`.

**Volver a la versión anterior** (desde `psets/proyecto/`, con MLflow levantado):

```
python -m servicio.promover <version_anterior>        # mueve el alias, no borra nada
python servicio/exportar_modelo.py                    # baja esa versión y su número
docker build -f servicio/Dockerfile -t grantmatch-servicio .
docker run --rm -p 8000:8000 grantmatch-servicio
curl localhost:8000/salud                             # version_modelo debe ser la anterior
```

Las estimaciones del lote guardan `version_modelo`, así que después de volver atrás se pueden recalcular solo las filas que estimó la versión descartada.

## Métricas del servicio

| Tipo | Métrica | Dónde | Por qué esta |
|---|---|---|---|
| Sistema | Latencia p50 y p95, errores de validación (422) y de servidor (5xx) | `GET /metricas` | Dicen si el servicio responde y si el lote le manda datos rotos. |
| Modelo (con verdad) | MAE en log10 y sesgo (real − estimado) por año y por versión | `python -m monitoreo.desempeno` | Es la métrica de desempeño real; el monto de un award se publica entre 1 mes y 2 años después, por eso se calcula con demora. |
| Modelo (sin verdad) | Mediana del log10 estimado y fracción de awards con un funder que el modelo no vio | `python -m monitoreo.desempeno` | Se calculan la misma noche y avisan antes de que llegue el monto real. |
| Datos | PSI de `funder_name` y `escala_apoyo` en los últimos awards | `GET /deriva` | Alerta de deriva de datos; ver `docs/monitoreo.md`. |

Cada estimación queda en `monitoreo/predicciones.jsonl` con un `id_prediccion`, el `award_key` de la OBT y la versión del modelo, para poder unirla después con el monto real.
