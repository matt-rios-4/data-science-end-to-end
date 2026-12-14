# Semana 11, Sesión 2: Esquemas de validación y evaluación de modelos

> Objetivo de la sesión: seleccionar un esquema de validación adecuado al contexto de los datos de tu proyecto (aleatorio, temporal, por grupo) y elegir la métrica de evaluación correcta según el costo relativo de cada tipo de error.

**Lectura previa de esta sesión:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://towardsdatascience.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 6 (desarrollo y evaluación de modelos offline).

## Requisitos antes de esta sesión

Nada nuevo que instalar: todo lo de hoy está en scikit-learn. Ten a mano tu `pipeline_proyecto.py` y el modelo final que elegiste la sesión pasada. Los laboratorios de hoy son notebooks, como los de la Semana 10 y la sesión pasada.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la paradoja de la exactitud (accuracy paradox)? ¿Qué métricas recomienda en su lugar?**

La paradoja de la exactitud es que un modelo puede tener una exactitud muy alta y ser inútil: si solo 5 de cada 100 casos son positivos, un modelo que siempre dice "no" acierta el 95 %, pero no detecta ni un caso. El artículo recomienda mirar métricas que dependen de la clase rara, como precisión, recall y F1 (y la matriz de confusión), según el costo de cada error.

**El artículo cita la ley de Goodhart: "cuando una medida se convierte en objetivo, deja de ser una buena medida". ¿Qué ejemplo da, y qué tiene que ver con elegir un modelo por una sola métrica?**

La ley de Goodhart dice que, cuando una métrica se vuelve la meta, la gente y los modelos se optimizan para ella y deja de medir lo que importaba. Para elegir un modelo, significa que quedarse con el de menor valor en una sola métrica puede darnos un modelo que "gana" en esa cifra y falla en lo que le importa al negocio; conviene mirar varias métricas y la que refleja el costo real.

## Pregunta de apertura

La sesión pasada elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

Cambiaría bastante menos de lo que parece solo si la prueba fuera enorme; con 595 viajes, otra división habría dado otro error, y la diferencia entre dos modelos cercanos (1.2754 contra 1.3016) puede ser ruido de esa división. En el registro solo vimos un número por modelo, así que la variación no se veía: hace falta repetir la evaluación con varios pliegues para saberlo.

## Ejercicio 1: tres formas de validar el mismo modelo

Notebook: [`starter/ejercicio1_validacion.ipynb`](./starter/ejercicio1_validacion.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Ya trae una función `evaluar` que corre una validación cruzada con el esquema que le pases y guarda el error de cada pliegue. Los 4 `TODO` son tres esquemas de validación y dos métricas. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** con una sola división, el gradient boosting dio 1.2754 y el bosque 1.3016. Con 5 pliegues al azar, ¿esperas que los cinco errores del gradient boosting sean parecidos entre sí? ¿Cuánto esperas que varíen?

Sí, espero que sean parecidos pero no iguales: cada pliegue mezcla viajes de todo el periodo, así que el error de cada uno debería estar cerca del promedio, con una variación pequeña, del orden de 0.03 a 0.05 alrededor de 1.23 (la corrida dio 1.28, 1.24, 1.16, 1.24, 1.23, desviación 0.036).

**Respuesta 2 (TODO 2):** en la validación temporal, cada pliegue entrena con los viajes anteriores y valida con los siguientes. ¿Esperas un error mayor o menor que con pliegues al azar? ¿Por qué?

Espero un error algo mayor: en la validación temporal el modelo nunca ve el futuro y debe predecir periodos más nuevos que los que vio, mientras que los pliegues al azar le dejan entrenar con viajes de las mismas semanas que valida. La corrida lo confirmó: promedio 1.3102 contra 1.2288, con más variación entre pliegues (0.070).

**Respuesta 3 (TODO 3):** en la validación por zona, ninguna zona de origen aparece a la vez en entrenamiento y en validación. ¿Qué pliegue crees que va a tener el peor error?

El peor será el pliegue con las zonas más raras o distintas (por ejemplo, un aeropuerto o una zona de tarifa fija): si esa zona no aparece en el entrenamiento, el modelo no tiene nada parecido de donde aprender. En la corrida, cuatro pliegues dieron entre 1.19 y 1.31 y uno llegó a 6.43.

**Respuesta 4 (TODO 4):** la app muestra una tarifa estimada antes del viaje, y el pasajero reclama si la real sale más de 20% por encima. ¿Qué métrica dice mejor cuántos reclamos va a haber: el MAE, el RMSE, o el porcentaje de viajes subestimados en más de 20%?

El porcentaje de viajes subestimados en más de 20 %, porque es exactamente lo que genera el reclamo. El MAE y el RMSE promedian todos los errores, también los de sobreestimar, que no generan reclamos. Con el gradient boosting: MAE 1.2754, RMSE 1.9213 y 4.4 % de viajes subestimados en más de 20 %.

**Lo que confirmó la tabla, esquema por esquema:**

- **Aleatorio, gradient boosting:** promedio 1.2288, desviación 0.0361, peor pliegue 1.28.
- **Aleatorio, bosque:** promedio 1.2880, desviación 0.0291, peor pliegue 1.34.
- **Temporal, gradient boosting:** promedio 1.3102, desviación 0.0696, peor pliegue 1.40.
- **Por zona, gradient boosting:** promedio 2.2996, desviación 2.0648, peor pliegue 6.43.

La división por zona es la más dura y la menos estable; la temporal es algo peor que la aleatoria; el gradient boosting le gana al bosque en la validación aleatoria por unos 0.06.

## Durante los ConcepTests

**ConcepTest 1. Tu voto, antes de discutir en pareja** (A, B, C o D):

Mi voto fue por la opción que dice que, para un modelo que predice hacia adelante en el tiempo, la validación temporal es la que da la estimación honesta del error, y no la validación cruzada al azar.

**Tu razonamiento:**

Con pliegues al azar, el modelo entrena con datos posteriores a los que valida, algo que no puede pasar en producción; eso hace que el error salga más optimista. La validación temporal imita el uso real: entrenar con el pasado y predecir el futuro.

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

No cambié de voto. La discusión en pareja solo confirmó el razonamiento: la corrida mostró el error temporal más alto que el aleatorio (1.31 contra 1.23), justo la diferencia que esperábamos.

**ConcepTest 2. Tu voto, antes de discutir en pareja** (A, B, C o D):

Mi voto fue por la opción que dice que un modelo con 95 % de exactitud en un problema con 5 % de fraudes puede no servir de nada, y que hay que mirar el recall y la precisión.

**Tu razonamiento:**

La línea base de "nunca hay fraude" ya tiene casi 95 % de exactitud y 0 % de recall, así que la exactitud no distingue un modelo útil de uno que no hace nada. El recall dice cuántos fraudes se detectan, que es lo que importa.

## Ejercicio 2: el 95% que no detecta nada

Solo o en pareja. Notebook: [`starter/ejercicio2_fraude_y_umbral.ipynb`](./starter/ejercicio2_fraude_y_umbral.ipynb), sobre [`starter/pagos_taxi.csv`](./starter/pagos_taxi.csv): 6000 pagos de la app de taxis, de los que unos 300 resultaron fraudulentos. Mismo esqueleto del Ejercicio 1, con un problema de clasificación. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿qué accuracy tiene la línea base que nunca predice fraude? ¿Y qué recall?

La línea base que nunca predice fraude tiene accuracy 0.9508 y recall 0.0000: acierta casi siempre y no detecta ningún fraude.

**Respuesta 2:** ¿cuánto mejora la accuracy del gradient boosting sobre la línea base, y cuánto mejora el recall? ¿Cuál de los dos números describe mejor lo que gana la empresa?

El gradient boosting sube la accuracy de 0.9508 a 0.9712 (solo 2 puntos), pero el recall pasa de 0 a 0.4610 (detecta 46 de cada 100 fraudes). Describe mejor lo que gana la empresa el recall: dinero de fraudes que se frenan.

**Respuesta 3:** con el umbral 0.5, ¿cuántos fraudes deja pasar el gradient boosting? ¿Qué umbral eligió el paso 5, y cuántos fraudes y falsas alarmas tiene con ese umbral?

Con el umbral 0.5 deja pasar 159 de los 295 fraudes (y marca 14 falsas alarmas). El paso 5 eligió el umbral 0.10, que deja pasar 122 fraudes y genera 222 falsas alarmas, con el costo total más bajo de la tabla (5546, contra 6402 con 0.5).

**Si terminas antes:** si la revisión manual de una falsa alarma costara 20 dólares en vez de 3, ¿el umbral elegido sube o baja? Cambia la constante y comprueba.

Sube. Con 20 dólares por falsa alarma el costo total mínimo de la tabla pasa a 0.50 (6640), contra 0.10 (9320): cada alarma falsa cuesta más, así que conviene revisar menos pagos y exigir más probabilidad antes de revisar.

## Ejercicio 3: la validación y la métrica de tu proyecto

Usa tu `pipeline_proyecto.py` y el modelo final de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: `validacion_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que evalúe tu modelo final (y el segundo mejor) con validación cruzada, con dos esquemas: el que corresponde a tus datos (temporal si predices el futuro, por grupo si la misma entidad aparece muchas veces, estratificado si clasificas una clase poco frecuente) y uno al azar, para comparar. El notebook guarda una tabla con el promedio, la desviación y cada pliegue.

### Entregable 2: la métrica del negocio

Escribe qué error es más caro en tu proyecto (sobreestimar o subestimar, un falso positivo o un falso negativo) y cuánto, aunque sea aproximado. Calcula en el mismo notebook una métrica que refleje ese costo, además de la métrica que venías usando.

### Entregable 3: respuestas

**¿Qué esquema de validación corresponde a tu proyecto, y por qué?**

El esquema temporal: GrantMatch predice el monto de awards nuevos, es decir, hacia adelante, así que cada pliegue entrena con los awards más viejos y valida con los siguientes. La validación al azar se usa solo como comparación.

**¿Cambió la conclusión entre el esquema al azar y el tuyo? Muestra los números.**

La conclusión sobre el modelo final casi no cambió: el MAE en log10 del gradient boosting fue 0.3150 con el esquema temporal y 0.3122 con el aleatorio, ambos muy por debajo de la línea base (0.4334 y 0.4570). Lo que sí cambió es la estabilidad: la desviación entre pliegues fue 0.026 en el temporal contra 0.0038 en el aleatorio, y el primer pliegue temporal, con los años más viejos, fue el peor (0.364).

**¿La diferencia entre tu modelo final y el segundo es mayor que la variación entre pliegues? ¿Sigues eligiendo el mismo?**

No. La diferencia entre el gradient boosting y el bosque con `min_samples_leaf=5` es de +0.0012 en el esquema temporal, mucho menor que la desviación entre pliegues (0.026 y 0.030), y gana solo en 2 de 5 pliegues. Son un empate técnico; sigo eligiendo el gradient boosting por tener un error igual de bajo, no sobreajustarse y poder explicarse, y porque ya es el modelo registrado.

**¿Qué métrica del negocio elegiste, y qué dice que no decía la anterior?**

Elegí el costo promedio por award, con pesos 1 por subestimar más de un factor 2 y 2 por sobreestimar más de un factor 2 (equivocarse por más de 0.301 en log10). Con él, el gradient boosting cuesta 0.522 por award contra 0.660 de la línea base. Dice algo que el MAE no decía: el MAE trata igual sobreestimar y subestimar; esta métrica cuenta cuánto se pierde con los errores serios y cuál de los dos lados cuesta más (en el modelo final, 14 % de los awards se sobreestiman y 24 % se subestiman por más de 2x).

## Antes de la próxima sesión

**Lectura:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic.

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?

La estimación de la tarifa antes de pedir el viaje no se puede calcular una noche antes para todos los casos, porque hay demasiados orígenes, destinos, horas y distancias posibles, y el pasajero la quiere ya: responde en el momento, en un par de segundos como máximo. Lo mismo vale para el fraude, que se decide al cobrar, en milisegundos o en un segundo. Lo único que se puede hacer por lotes son las reservas programadas del día siguiente, que ya se conocen de antemano.
