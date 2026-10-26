# Semana 9, Sesión 2: Pipeline reproducible de features

> Objetivo de la sesión: construir un pipeline de transformación reproducible con scikit-learn (imputación, codificación, escalado) para el dataset de tu proyecto, que evite la fuga de información entre entrenamiento y validación.

**Lectura previa de esta sesión:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

**Referencia de esta sesión:** [Pipelines and composite estimators (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/compose.html).

## Requisitos antes de esta sesión

Instala scikit-learn:

```
pip install scikit-learn
```

Verifica con:

```
python3 -c "import sklearn; print(sklearn.__version__)"
```

Este laboratorio usa `sparse_output=False` en `OneHotEncoder`, disponible desde scikit-learn 1.2. Si tu versión es anterior, actualízala con `pip install --upgrade scikit-learn`.

Ten a mano el script de features de tu proyecto de la sesión pasada.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la fuga de información, y por qué un modelo con fuga puede verse excelente en la evaluación y fallar en producción?**

Para el artículo, hay fuga cuando información del conjunto de prueba se cuela en el de entrenamiento. El resultado son métricas demasiado buenas al entrenar y evaluar, y mal desempeño cuando el modelo se usa de verdad, porque memorizó información que no debía conocer. El artículo lo compara con estudiar para un examen cuando las preguntas se filtraron.

**El artículo describe varias formas en que se produce una fuga. ¿Cuál de ellas viste la sesión pasada con la duración del viaje?**

La fuga por la variable objetivo (target leakage): incluir una variable que en realidad es consecuencia del objetivo o que no se conoce al momento de predecir. La duración del viaje es así, porque solo se sabe cuando el viaje termina. Es parecido al ejemplo del artículo de las llamadas a servicio al cliente, que aparecen porque el cliente ya decidió irse.

## Pregunta de apertura

Para escalar la distancia, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

Con los de entrenamiento. Si se calcula con todos, la media y la desviación incluyen viajes de la prueba, que el modelo no debería conocer. Sí cambia algo, porque la evaluación queda un poco optimista.

## Ejercicio 1: encontrar y corregir la fuga

Enunciado: [`starter/viajes_features.csv`](./starter/viajes_features.csv) tiene los viajes de taxi con las features de la sesión pasada, sin los errores confirmados, y con la distancia 0 y los 0 pasajeros marcados como faltantes. Un compañero imputa y escala la distancia y los pasajeros con todo el dataset, después divide en entrenamiento y prueba, y entrena una regresión lineal. El código está en la diapositiva.

**Respuesta 1, antes de ver la solución:** ¿en qué línea entra el conjunto de prueba al entrenamiento?

En las dos primeras transformaciones, que se hacen antes de `train_test_split`. `SimpleImputer(strategy="median").fit_transform(X_fuga[NUMERICAS])` calcula la mediana con todas las filas, y `StandardScaler().fit_transform(...)` calcula la media y la desviación con todas. Por ahí la prueba entra al entrenamiento.

**Respuesta 2:** ¿cuánto esperas que cambie el error absoluto medio en prueba al corregir la fuga? Si casi no cambia, ¿significa que no había fuga?

Esperaba un cambio chico y fue así: el MAE en prueba pasó de 2.5276 con fuga a 2.5274 corregido, una diferencia de -0.0002. Eso no quiere decir que no hubiera fuga. Con 3 000 viajes las medianas casi no cambian (6.93 contra 6.94 en distancia), así que el efecto es mínimo. Con menos datos, con atípicos o con transformaciones más fuertes la diferencia sí se notaría.

**La formulación completa, tal como la resuelvo yo:**

El script es `ejercicio1/fuga.py`. Compara la versión del compañero (imputar y escalar con todo el dataset y después dividir) con la corregida (dividir primero, y que el imputador y el escalador aprendan solo con entrenamiento y se apliquen a la prueba). El MAE en prueba es 2.5276 con fuga y 2.5274 corregido. Las medianas son 6.93 km y 1 pasajero con todo el dataset, y 6.94 y 1 solo con entrenamiento.

## Ejercicio 2: el pipeline completo

Solo o en pareja. Parte de la plantilla [`plantilla-ejercicio2/pipeline_completo.py`](./plantilla-ejercicio2/pipeline_completo.py) y córrela desde su carpeta. Completa los 5 `TODO`: división, `ColumnTransformer` con tres grupos de columnas, `fit` solo con entrenamiento, verificación de las medianas, y un viaje desde una zona que el entrenamiento nunca vio.

**Respuesta 1:** ¿cuántas columnas quedan después de preparar los datos? Explica de dónde sale ese número a partir de los tres grupos de columnas.

Quedan 25 columnas. Vienen de 2 numéricas (`distancia_km` y `pasajeros`, imputadas y escaladas), 18 del one-hot de las 3 categóricas (8 de `zona_origen`, 8 de `zona_destino` y 2 de `metodo_pago`) y 5 que pasan sin cambios (`hora_sin`, `hora_cos`, `es_fin_de_semana`, `es_hora_pico` y `es_tarifa_fija`). Entrenamiento queda en (2380, 25) y prueba en (595, 25).

**Respuesta 2:** ¿las medianas que aprendió el imputador coinciden con las de entrenamiento o con las de todo el dataset? ¿Qué demuestra eso?

Coinciden con las de entrenamiento (6.94 en distancia y 1.0 en pasajeros) y no con las de todo el dataset (6.93 en distancia). Eso demuestra que el imputador aprendió solo con las filas de entrenamiento.

**Respuesta 3:** ¿qué le pasa al viaje desde el Bronx? ¿Qué habría pasado con `pd.get_dummies` aplicado por separado a ese viaje?

El viaje queda con las mismas 25 columnas y con las 8 columnas de `zona_origen` en 0, ninguna en 1. El `OneHotEncoder` con `handle_unknown="ignore"` toma la zona desconocida como ninguna de las conocidas y no falla. Con `pd.get_dummies` aplicado solo a ese viaje saldría una única columna `zona_origen_Bronx`, con otra forma y otros nombres que en entrenamiento, y el modelo no podría usarla.

## Ejercicio 3: el pipeline de tu proyecto

Usa tu archivo con las 2 features de la sesión pasada y la plantilla [`plantilla-pipeline/pipeline_proyecto.py`](./plantilla-pipeline/pipeline_proyecto.py).

### Paso 1: clasifica tus columnas (5 minutos)

Escribe qué columnas son numéricas, cuáles categóricas y cuáles ya están listas, y cuál es el objetivo. Deja fuera toda columna que no exista al momento de predecir.

El objetivo es `log_amount_usd`. Numéricas: `duracion_anios` e `institutions_count`. Categóricas: `escala_apoyo`, `funder_name`, `funding_type` y `lead_institution_type`. Ya lista: `has_description` (0 o 1). Dejé fuera lo que no existe cuando se otorga el award, que es `funded_outputs_count`, las citas y cualquier columna de la publicación, y también `amount`, `currency` y `amount_usd`, porque son el objetivo en otra forma.

### Paso 2: decide cómo dividir (5 minutos)

¿Tu modelo predice el futuro a partir de filas con fecha? Si sí, divide por fecha; si no, al azar. Justifica.

Divido por fecha, porque el modelo va a estimar el monto de awards nuevos, es decir, predice hacia adelante. El corte es `award_start_date` del 2020-01-01 en adelante. Entrenamiento va de 1972-06 a 2019-12 (7 087 awards) y prueba de 2020-01 a 2025-12 (2 477 awards, el 26 %). Un corte al azar metería awards recientes en el entrenamiento y la evaluación saldría optimista. Los 47 awards sin fecha de inicio quedan fuera porque no se pueden ubicar en el tiempo.

### Paso 3: construye y corre el pipeline (15 minutos)

Completa la plantilla y córrela. Anota la forma de los conjuntos de entrenamiento y prueba ya preparados, y la lista de columnas que produce.

El script es `plantilla-pipeline/pipeline_proyecto.py`. Entrenamiento queda en (7087, 56) y prueba en (2477, 56). Las 56 columnas son 2 numéricas, 53 de one-hot (3 de `escala_apoyo`, 32 de `funder_name`, 9 de `funding_type` y 9 de `lead_institution_type`) y 1 ya lista (`has_description`). Para comprobar que sirve, el MAE en prueba (en log10) baja de 0.396, prediciendo siempre la mediana, a 0.323 con una regresión Ridge. En prueba aparecen 5 funders que el entrenamiento nunca vio, y `handle_unknown="ignore"` los deja en ceros.

## Antes de la próxima sesión

**Lectura:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

Que está sobreajustado: memorizó el entrenamiento, con todo y su ruido, y no generaliza a datos nuevos. Se nota justo en esa diferencia entre el error de entrenamiento y el de prueba.
