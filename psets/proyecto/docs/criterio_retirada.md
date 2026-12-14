# Criterio de retirada del modelo de monto

El criterio está escrito antes de que pase nada. Cada condición usa una métrica que el monitoreo ya registra (`GET /metricas`, `GET /deriva` y `python -m monitoreo.desempeno`).

## Qué reemplaza al modelo si se apaga

La línea base del PSet 3: estimar siempre la mediana del `log10(monto)` de entrenamiento, es decir, un monto típico de unos 300 mil dólares para cualquier award. Su error es peor (MAE de 0.396 en log10, un factor de 2.49 contra 1.97 del modelo), pero es estable y no depende de ningún servicio. Mientras está apagado, quien usa la estimación pierde la señal de qué convocatorias son grandes: todas se ven iguales, y el investigador corre el riesgo de descartar una convocatoria grande.

## Las condiciones

| Condición | Métrica (dónde se ve) | Umbral y períodos | Respuesta | Por qué ese número |
|---|---|---|---|---|
| Deriva de datos | PSI de `funder_name` o de `escala_apoyo` (`/deriva`) | Mayor que 0.20 con la ventana llena (100 awards), en 3 ventanas seguidas | **Revisar** | En la simulación, una ventana normal pasa 0.20 solo el 1 % de las veces; tres seguidas ya no es azar. |
| Error general | MAE en log10 por año, con al menos 20 montos publicados (`desempeno.py`) | Mayor que 0.37 (1.25 veces el de prueba, 0.2947) en 2 años seguidos | **Ajustar** (reentrenar con los datos nuevos) | Un 25 % más de error es un factor de 2.35 en el monto, contra 1.97 de prueba. Dos años descartan un año atípico. |
| Estimaciones desplazadas | Mediana del log10 estimado por año (`desempeno.py`) | Se aleja más de 0.30 de la de prueba (5.6), con al menos 20 estimaciones | **Revisar** | 0.30 en log10 es un factor de 2: llegan awards de otro tamaño que el modelo no vio. |
| Funders nuevos | Fracción de estimaciones con `funder_conocido = false` (`desempeno.py`) | Más del 20 % en un año | **Ajustar** | Un funder que el modelo no vio se estima solo con duración, escala e instituciones. |
| Error grave | MAE en log10 con al menos 20 montos publicados | Mayor que 0.40 (peor que la línea base: 0.396) en 2 años seguidos | **Retirar** | Si el modelo se equivoca más que la mediana fija, usarlo cuesta más que no usarlo. |
| Servicio roto | Errores de servidor (5xx) en `/metricas` | Alguno, durante una corrida del lote | **Revisar** | Un 5xx no debería ocurrir con datos válidos; el lote entero queda en duda. |

## Al menos una condición por grupo

El modelo no se equivoca igual para todos. En los awards de prueba (desde 2020):

| Grupo | Awards | MAE log10 | Sesgo (real − estimado) |
|---|---|---|---|
| Todos | 2 477 | 0.295 | +0.11 |
| Awards de 1 M USD o más | 628 | 0.529 | **+0.49** (se subestima casi un factor 3) |
| Awards de menos de 1 M USD | 1 849 | 0.215 | −0.03 |
| U.S. Department of Energy | 96 | 0.530 | +0.45 |
| Funders con pocos awards (menos de 30) | — | más alto | se juzgan solo con al menos 30 montos |

- **Condición por grupo:** si el sesgo de los awards de 1 M USD o más pasa de +0.60 (hoy +0.49) o el de cualquier funder con al menos 30 montos publicados pasa de +0.60 (el Departamento de Energía está en +0.45), se **ajusta** el modelo. El mínimo de 30 casos evita juzgar un funder por tres awards.
- El sesgo positivo es el error caro: una convocatoria de varios millones estimada en unos cientos de miles lleva al investigador a no leerla.

## Qué riesgo justifica cada condición

- **Operativo:** un monto subestimado hace que el investigador deje pasar una convocatoria grande; uno sobreestimado, que pierda tiempo en una chica. El primero cuesta más. Esto justifica el error grave, el error general y el sesgo de los grandes.
- **Ético:** el modelo estima mejor a los funders con muchos awards (NSF, NIH) que a los que tienen pocos. Los investigadores que dependen de esos funders menores reciben estimaciones peores y no pueden saberlo ni reclamar. Esto justifica las condiciones por grupo y la de funders nuevos.

## Quién decide y quién se entera

| Respuesta | Decide | Se entera |
|---|---|---|
| Revisar | Quien mantiene el servicio | El equipo del proyecto (queda anotado en el registro del lote) |
| Ajustar | El equipo del proyecto | El profesor/responsable del proyecto, y se registra una versión nueva en MLflow |
| Retirar | El equipo del proyecto, con aprobación del responsable | Quien use las estimaciones: se mueve el alias a la línea base y se avisa antes de apagar |

**Para volver a producción** una versión nueva tiene que bajar el MAE por debajo del de prueba (0.2947) sobre el mismo corte por fecha, no empeorar el sesgo de los awards grandes, pasar las pruebas (`pytest psets/proyecto`) y quedar registrada con su `run_id` en `grantmatch-monto`.

## Lo que este criterio no ve

Un modelo que empeora sin que ninguna condición se cumpla: un cambio lento. Si el error sube poco cada año (de 0.29 a 0.33, siempre por debajo del 0.37) nunca llega al umbral, aunque a los tres años haya perdido casi 15 % de precisión. También: awards cuyo monto nunca se publica (el 95 % del catálogo no lo informa), de los que no hay verdad con que medir el error. Para ellos solo funcionan los indicadores sin verdad (mediana estimada y funders nuevos).
