# Semana 9, Sesión 1: Ingeniería de características: principios aplicados

> Objetivo de la sesión: explicar por qué una misma variable cruda puede necesitar codificaciones distintas según el modelo que la consuma, y diseñar al menos dos features derivadas para el dataset de tu proyecto.

**Lectura previa de esta sesión:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen (O'Reilly, 2022), Capítulo 5: Feature Engineering.

## Requisitos antes de esta sesión

pandas y matplotlib, de la sesión pasada. numpy se instala junto con pandas; verifica con:

```
python3 -c "import numpy; print(numpy.__version__)"
```

Ten a mano tu notebook de exploración de la Semana 8, Sesión 2: las features de hoy salen de tus 3 hallazgos.

Los laboratorios de hoy siguen siendo notebooks: diseñar una feature es probar varias ideas y mirar cuál aporta. La próxima sesión, las features que se queden pasan a un script, que es lo que corre en producción.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué diferencia a una feature que tiene sentido de negocio de una que solo mejora una métrica?**

Según el artículo, una feature con sentido de negocio representa un comportamiento que se puede explicar a las personas del negocio, y por eso ayuda a que confíen en el modelo. Una que solo mejora una métrica sale de sumar y multiplicar columnas sin criterio: es poco probable que resulte predictiva y no se puede justificar. El artículo propone tres formas de hacerlas con sentido: ratios, tendencias y granularidad.

**Elige uno de los ejemplos del artículo: ¿qué conocimiento del negocio traduce a una columna, y cómo?**

El ejemplo de las transacciones online. Dos clientes hacen 5 transacciones online, pero uno hizo 100 en total y el otro 5. Con el número solo parecen iguales. Si se divide entre el total de transacciones, queda 5 % contra 100 %, y eso dice que el segundo compra solo online. El conocimiento del negocio (qué tan comprometido está el cliente con lo online) se convierte en una columna de proporción.

## Pregunta de apertura

La exploración encontró dos patrones que no existen como columnas: la tarifa fija entre JFK y Manhattan, y viajes que cuestan más por kilómetro a ciertas horas. El modelo solo ve columnas. ¿Cómo le das esa información?

Convirtiéndola en columnas que el modelo sí pueda leer: una bandera `es_tarifa_fija` para los viajes entre JFK y Manhattan, y variables calculadas desde la fecha, como `es_hora_pico` y la hora como ciclo con seno y coseno.

## Ejercicio 1: features de fecha y hora

Notebook: [`starter/ejercicio1_features_tiempo.ipynb`](./starter/ejercicio1_features_tiempo.ipynb), sobre [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv), el mismo dataset de la sesión pasada. Ya quita los errores confirmados, convierte `fecha_hora_inicio` y compara la tarifa por kilómetro según la hora pico; faltan 4 `TODO`: hora, día de la semana, fin de semana, hora pico y la hora como ciclo. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 4), antes de ver la solución:** si dejas la hora como un número del 0 al 23, ¿qué tan lejos queda la hora 23 de la hora 0 para un modelo que mide distancias entre números? ¿Y en el reloj?

Como número, la hora 23 queda a 23 unidades de la hora 0, que es la distancia máxima, aunque en el reloj están a una hora. Con `hora_sin` y `hora_cos` esa distancia baja a 0.26.

**Respuesta 2 (TODO 3):** sin el TODO 3, el Paso 4 muestra un solo grupo. Con la hora pico construida, ¿esperas que la tarifa por kilómetro sea más alta o más baja en hora pico? ¿Por qué, si la tarifa depende de la distancia y de la duración?

Una parte, pero chica. La duración sube cuando hay tráfico y `es_hora_pico` recoge eso: sin contar los viajes de JFK, la mediana de tarifa por km es 3.53 en hora pico y 3.23 fuera de ella (9 % más). Pero la duración correlaciona 0.956 con la tarifa sobre todo porque es casi la distancia (0.93 entre las dos), y `es_hora_pico` correlaciona solo 0.027 con la tarifa. Aporta algo, pero poco.

**Respuesta 3:** la duración del viaje no existe al pedir el taxi, pero la hora sí. ¿Qué parte de lo que la duración le diría al modelo puede traer `es_hora_pico`?

El script es `starter/features_fecha.py`. Crea `hora`, `dia_semana`, `es_fin_de_semana`, `es_hora_pico` (lunes a viernes, de 7 a 9 y de 16 a 19) y `hora_sin` y `hora_cos`. Con 2 975 viajes sin errores, la mediana de tarifa por km (sin JFK) es 3.53 en hora pico (786 viajes) y 3.23 fuera (1 795), y 3.38 entre semana contra 3.22 en fin de semana.

## Ejercicio 2: zona, codificación y disponibilidad

Solo o en pareja. Notebook: [`starter/ejercicio2_features_zona.ipynb`](./starter/ejercicio2_features_zona.ipynb), sobre el mismo `viajes_taxi.csv`. Completa los 4 `TODO`. La última celda imprime una comprobación por TODO: complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿cuántos viajes tienen `es_tarifa_fija` en 1, y qué tarifa mínima y máxima tienen? ¿Qué te dice eso sobre lo que un modelo lineal puede aprender con esta columna?

300 viajes tienen `es_tarifa_fija` en 1 y su tarifa mínima y máxima es 70.0 en ambos casos, o sea que todos cuestan lo mismo (el resto promedia 21.64). Un modelo lineal con solo la distancia no puede aprender eso, porque cobraría más al que viaja más lejos. Con la bandera aprende un nivel propio de 70 para esos viajes, sin importar los kilómetros.

**Respuesta 2:** ¿cuántas columnas crea one-hot para la zona de origen, y cuántas la codificación ordinal? Si el modelo es una regresión lineal, ¿cuál de las dos usarías, y por qué la otra le da información falsa?

El one-hot crea 8 columnas, una por zona de origen, y la ordinal 1. En una regresión lineal usaría el one-hot. La ordinal numera las zonas en orden alfabético (Brooklyn 0, Harlem 1, ... Upper West Side 7), y el modelo creería que hay un orden y una distancia entre zonas que en realidad no existen. Con el one-hot cada zona tiene su propio coeficiente.

**Respuesta 3:** ¿qué columnas del dataset no existen al pedir el taxi? ¿Qué pasaría con el modelo si las usaras para entrenar?

No existen cuando alguien pide el taxi: `duracion_min` (se sabe al terminar), `propina` (se da al terminar) y la `tarifa`, que es lo que se quiere predecir. `id_viaje` tampoco aporta. Si se entrenara con la duración o la propina el modelo se vería casi perfecto, pero en la práctica no tendría esos valores: sería fuga de información.

## Ejercicio 3: dos features para tu proyecto

Usa el mismo archivo de tu exploración de la Semana 8 y copia la plantilla [`plantilla-features/features_proyecto.ipynb`](./plantilla-features/features_proyecto.ipynb) a `psets/proyecto/modelado/`, al lado de tu notebook de exploración. Todo lo que pide este ejercicio queda en el notebook: el código de cada feature, la evidencia y la justificación en las celdas de texto.

### Paso 1: el momento de la predicción (5 minutos)

Escribe qué predice tu modelo y en qué momento: qué información existe en ese instante y cuál todavía no.

El modelo predice el monto en USD de un award en el momento en que un funder lo otorga. En ese momento ya se conocen el funder, el tipo de apoyo (`funding_type`), las fechas de inicio y fin, la institución líder, el número de instituciones y si el award tiene descripción. Todavía no existen las publicaciones que va a financiar ni nada que salga de ellas (`funded_outputs_count`, citas, `fwci`, año de publicación). Por eso dejo fuera `funded_outputs_count`, aunque tiene una correlación de Spearman de 0.48 con el monto: se conoce después, así que sería fuga.

### Paso 2: construye las 2 features (15 minutos)

Completa la plantilla con 2 columnas nuevas, derivadas de las existentes. Al menos una tiene que salir de uno de tus hallazgos de la exploración.

El script es `plantilla-features/features_proyecto.py`. Uso una fila por award con monto en USD (9 611 awards) y el objetivo `log_amount_usd`, que es el log10 del monto. La feature 1 es `duracion_anios`, que es `duration_days` entre 365.25. La feature 2 es `escala_apoyo`, que agrupa `funding_type` en individual (fellowship, career_development, training), centro (cooperative_agreement, program, contract) y proyecto (todo lo demás, como grant y research). Guarda `awards_features.csv` para la siguiente sesión.

### Paso 3: justifica cada feature (5 minutos)

Debajo de cada feature: de qué hallazgo o conocimiento del dominio sale, qué evidencia muestra que aporta, y por qué existe en el momento de predecir. Si alguna es categórica, di qué codificación usarías según el modelo que planeas entrenar. Antes de hacer commit, reinicia el kernel y corre todo.

**Ruta de tu notebook de features en tu fork:**

Feature 1, `duracion_anios`: sale de las fechas de inicio y fin del award, porque un financiamiento más largo suele costar más. Su correlación con el log10 del monto es 0.363. La tienen 9 363 de los 9 611 awards; los 248 que no (2,6 %) se imputarán con la mediana. Existe cuando se otorga el award porque son las fechas del convenio. Es numérica, así que se escala.

**Feature 2:**

Feature 2, `escala_apoyo`: una beca individual, un proyecto de investigación y un acuerdo que financia un centro no tienen el mismo tamaño. La mediana del monto es 216 000 USD en individual (408 awards), 500 000 en proyecto (8 571) y 5 764 519 en centro (632), más de 25 veces entre la primera y la última. `funding_type` se conoce al otorgar el award. Como es categórica y sin un orden claro, para un modelo lineal la codificaría con one-hot; con árboles podría servir una codificación ordinal.

## Antes de la próxima sesión

**Lectura:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

Para escalar la distancia antes de entrenar, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

Con los de entrenamiento, no con todos. Si se calcula con todos, la media y la desviación incluyen datos de la prueba y la evaluación sale un poco optimista. Sí cambia el resultado, aunque con muchos datos bien mezclados la diferencia puede ser muy chica (en la sesión 2 el error cambia solo en 0.0002).
