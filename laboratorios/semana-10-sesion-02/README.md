# Semana 10, Sesión 2: Entrenamiento y comparación de modelos II: ¿ensamblaje, red neuronal simple o un LLM?

> Objetivo de la sesión: comparar, sobre el problema de tu proyecto, un modelo de ensamblaje, una red neuronal simple entrenada con una librería de alto nivel y un LLM usado vía prompting, y decidir cuál conviene según desempeño, costo y explicabilidad.

**Lectura previa de esta sesión:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

**Referencia de esta sesión:** [Neural network models, supervised (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/neural_networks_supervised.html).

## Requisitos antes de esta sesión

- Nada nuevo que instalar: la red neuronal es `MLPRegressor`, de scikit-learn.
- Acceso a un LLM de chat (ChatGPT, Claude, Gemini u otro; la versión gratuita alcanza), para el Ejercicio 2.
- La tabla de resultados de tu proyecto de la sesión pasada, y tu `pipeline_proyecto.py`.

Como la sesión pasada, los laboratorios son notebooks que importan la preparación de un script (`preparacion_taxis.py` en los Ejercicios 1 y 2, tu `pipeline_proyecto.py` en el 3).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿para qué tipo de datos y de problema conviene el aprendizaje automático clásico, y para cuál un LLM?**

El aprendizaje automático clásico conviene con datos estructurados o tabulares y tareas concretas (clasificación, regresión, forecasting), aun con pocos datos y en un computador normal. El LLM está pensado para lenguaje: conversar, resumir, generar texto, y necesita cantidades enormes de texto y muchos recursos para entrenarse.

**El artículo compara las dos opciones en datos, costo y explicabilidad. ¿Cuál de esas tres diferencias pesa más para tu proyecto?**

La explicabilidad. Un investigador que ve que un award vale unos 300 000 dólares quiere saber por qué, y con un ensamblaje puedo decirle qué pesó más (la duración, el tipo de apoyo, el funder). Los datos de GrantMatch son una tabla, que es lo que mejor hace el aprendizaje clásico, y el costo importa menos porque el modelo corre en mi propio servidor.

## Pregunta de apertura

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

Además del error mediría: el costo por predicción y por mes (el ensamblaje y la red corren en mi servidor; el LLM se paga por token), el tiempo de entrenamiento y la latencia de cada respuesta, si da el mismo resultado cada vez que se le pregunta lo mismo, si puedo explicar por qué dio una tarifa (importa para mostrársela a un conductor o a un pasajero que reclama), y qué tan fácil es mantenerlo cuando cambian los datos.

## Ejercicio 1: una red neuronal frente al ensamblaje

Notebook: [`starter/ejercicio1_red_neuronal.ipynb`](./starter/ejercicio1_red_neuronal.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv). Ya entrena el gradient boosting de la sesión pasada con la misma preparación y la misma división, importadas de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Los 3 `TODO` son la red neuronal, cuántos parámetros aprendió y qué columnas usa más el ensamblaje. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** sin resolver, la red sale peor que el ensamblaje y aparece una advertencia `ConvergenceWarning`. ¿Qué crees que significa? ¿Qué esperas al dejarla entrenar hasta 1000 iteraciones?

El `ConvergenceWarning` quiere decir que el entrenamiento se detuvo en el máximo de iteraciones por defecto (200) antes de converger, o sea que la red todavía no terminaba de aprender. Con hasta 1000 iteraciones esperaba que convergiera y mejorara, y así fue: usó 692 iteraciones, ya sin advertencia, y bajó el error en prueba de peor que el ensamblaje a 1.1695, mejor que el 1.2754 del gradient boosting.

**Respuesta 2 (TODO 2):** una capa oculta de 64 neuronas recibe las 25 columnas preparadas y entrega una tarifa. ¿Cuántos números tiene que aprender?

1 729 números: 25 columnas x 64 neuronas = 1 600 pesos, más 64 sesgos de la capa oculta, más 64 pesos hacia la salida y 1 sesgo final (1 600 + 64 + 64 + 1).

**Respuesta 3 (TODO 3):** ¿qué columna esperas que el ensamblaje use más? Si la app le muestra al conductor por qué la tarifa estimada es 70 dólares, ¿cuál de los dos modelos te permite responder?

Espero que use sobre todo `distancia_km`, y así salió: 98.2 % de la importancia, seguida de lejos por `es_tarifa_fija` (1.2 %) y `es_hora_pico` (0.3 %). Para explicarle al conductor por qué la tarifa es de 70 dólares me sirve el ensamblaje: puedo decir que es un viaje de tarifa fija al aeropuerto. La red tiene 1 729 números sin significado por separado, no me permite dar una razón.

**Lo que confirmó la salida, TODO por TODO:**

| Modelo | Entrenamiento | Prueba | Tiempo |
|---|---|---|---|
| gradient boosting | 1.0705 | 1.2754 | 0.26 s |
| red neuronal | 1.0882 | 1.1695 | 3.9 s |

La red tiene 1 729 parámetros, usó 692 iteraciones y es la mejor en prueba, pero tarda unas 15 veces más. Las 3 columnas más importantes del ensamblaje son `distancia_km` (0.982), `es_tarifa_fija` (0.012) y `es_hora_pico` (0.003).

## Ejercicio 2: tres soluciones sobre los mismos 20 viajes

Solo o en pareja. Notebook: [`starter/ejercicio2_tres_soluciones.ipynb`](./starter/ejercicio2_tres_soluciones.ipynb), sobre el mismo `viajes_features.csv`. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación.

1. Completa los `TODO` 1 a 3 y corre las celdas hasta la que escribe `prompt_llm.txt`: 30 viajes con su tarifa como ejemplos y 20 viajes sin tarifa.
2. Copia `prompt_llm.txt` completo en un LLM de chat. Guarda los 20 números que responda, uno por línea, en `respuestas_llm.txt`, en la carpeta `starter`.
3. Completa los pasos 4 y 5 y corre sus celdas y la de la comprobación hasta que todas digan `OK`. Los modelos ya están entrenados en el kernel: no hace falta volver a correr las celdas de arriba. Para el paso 5, busca el precio por millón de tokens de entrada del modelo que usaste en la página de precios de su proveedor.

**Respuesta 1:** ¿qué LLM usaste? Completa la tabla con los números de tu corrida.

Usé Claude Sonnet 5.5. El error es el error absoluto medio en dólares sobre los mismos 20 viajes de prueba.

| | Error en los 20 viajes | Costo de entrenar | Costo de 10 000 viajes al mes | ¿Puedes explicar una predicción? |
|---|---|---|---|---|
| Gradient boosting | 0.8957 | 0.26 s en mi computador, sin costo en dinero | 0 dólares (corre en mi propio servidor) | A medias: sé qué columnas pesan (`distancia_km` casi 98 %), pero no puedo desarmar el cálculo de un viaje |
| Red neuronal | 0.9637 | 3.4 s en mi computador, sin costo en dinero | 0 dólares (corre en mi propio servidor) | No: son 1 729 números que no significan nada por separado |
| LLM (Claude Sonnet 5.5) | 1.3845 | No se entrena: aprende de los 30 ejemplos del prompt | 0.74 dólares (738 tokens por prompt, 500 prompts, 2 dólares por millón de tokens) | Puede escribir una explicación, pero no es la razón real del número |

**Respuesta 2:** corre el mismo prompt otra vez, en una conversación nueva. ¿Te dio los mismos 20 números? ¿Qué problema le trae eso a una app que le cobra al pasajero?

No. Repetí el mismo prompt en una conversación nueva (otra instancia de Claude, sin ver mi primera respuesta, guardada en `starter/respuestas_llm_segunda_corrida.txt`) y solo 3 de los 20 números coincidieron; las respuestas se diferenciaban en promedio por 0.67 dólares y hasta por 1.30 en un viaje. El error en los 20 viajes pasó de 1.3845 a 1.0995 solo por volver a preguntar. Para una app que le cobra al pasajero es un problema grave: el mismo viaje podría tener tarifas distintas según el día o la conversación, no se puede reproducir ni auditar un cobro, y no sé cuál de las dos estimaciones es "la del modelo". El ensamblaje y la red, en cambio, dan el mismo número para el mismo viaje.

**Respuesta 3:** busca en tus 20 respuestas la peor predicción del LLM. ¿Qué tiene de particular ese viaje? ¿Lo habría aprendido el ensamblaje con las 2380 filas de entrenamiento?

El peor fue el viaje de Midtown a Upper East Side de 4.37 km, en fin de semana y sin dato de pasajeros: real 13.81 dólares, el LLM dijo 17.20 (error de 3.39). Lo particular es que es fin de semana: en los datos los viajes de fin de semana cuestan algo menos por km (mediana de 3.22 contra 3.38 entre semana, sin contar JFK) y el LLM, que cobró lo mismo que un día de semana, no lo tuvo en cuenta. El ensamblaje tiene 2 380 filas para ver ese patrón y estimó 15.68, mejor que el LLM pero también se pasó: el efecto es chico y ninguno lo capturó del todo.

**Si terminas antes:** el error en los 20 viajes de muestra no es el mismo que en los 595 de prueba. ¿Por qué no se mide el LLM sobre los 595, y qué tan confiable es una comparación sobre 20?

Porque cada consulta es manual (copiar el prompt y pegar la respuesta) y cuesta dinero, y 595 viajes en un solo prompt no caben cómodamente. Una comparación sobre 20 viajes es muy ruidosa: en esos 20 el gradient boosting le gana a la red (0.8957 contra 0.9637), pero en los 595 de prueba pasa al revés (1.2754 contra 1.1695). Con tan pocos viajes un par de casos raros mueven el promedio, así que la diferencia entre los modelos no es confiable; el LLM, con 1.3845, sí quedó claramente atrás.

## Ejercicio 3: ¿qué solución conviene para tu proyecto?

Usa tu pipeline y la tabla de resultados de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: `comparar_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que importe de ahí tu preparación y tu división, y entrene el mejor ensamblaje de la sesión pasada y una red neuronal simple (`MLPRegressor` o `MLPClassifier`), y registre para cada uno la métrica de prueba, los segundos de entrenamiento y, para la red, la cantidad de parámetros.

### Entregable 2: la prueba del LLM

Elige 10 filas de tu conjunto de prueba y escribe un prompt con algunas filas de entrenamiento como ejemplos, como el de `prompt_llm.txt`. Pásalo a un LLM y registra su métrica sobre esas 10 filas, junto con la de tus dos modelos sobre las mismas 10. Si tu problema no se puede plantear así (por ejemplo, porque cada predicción necesita una historia larga), explica por qué; eso también es una respuesta.

### Entregable 3: la decisión

Una tabla con las tres opciones (métrica, costo, explicabilidad) y un párrafo que diga cuál usarías en tu proyecto y por qué, con los números de tu tabla.

| Opción | Error en 10 awards (log10) | Error en los 2 477 awards de prueba | Costo | Explicabilidad |
|---|---|---|---|---|
| Gradient boosting | 0.3211 (factor 2.09) | 0.2947 (factor 1.97) | Entrena en 0.7 s; 0 dólares al mes (corre en mi servidor) | Sí, a nivel global: duración 52 %, `cooperative_agreement` 9 %, NSF 8 % |
| Red neuronal (32 neuronas) | 0.3171 (factor 2.08) | 0.2971 (factor 1.98) | Entrena en 3.4 s, 1 857 parámetros; 0 dólares al mes | No: pesos sin significado individual |
| LLM (Claude Sonnet 5.5) | 0.3494 (factor 2.24) | No se midió (solo 10 awards) | Sin entrenamiento; 1.57 dólares por 10 000 awards al mes (788 tokens por prompt, 1 000 prompts) | Escribe una explicación en texto, pero no es la razón real del número |

Usaría el gradient boosting. En los 10 awards los tres quedan muy cerca (0.32, 0.32 y 0.35 de error en log10, o sea equivocarse por un factor de 2 a 2.2), y con 10 awards esa diferencia es ruido. Donde sí hay evidencia, en los 2 477 awards de prueba, el gradient boosting y la red empatan (0.2947 contra 0.2971), así que no hay motivo para pagar la red: es 5 veces más lenta de entrenar (3.4 s contra 0.7 s), no se puede explicar y no mejora. El LLM no mejora (0.3494), cuesta dinero (1.57 dólares por 10 000 awards, que sube con cada prompt), no es explicable y no es reproducible: el mismo prompt puede dar otros números. Con el gradient boosting puedo decirle al investigador qué pesó en la estimación (la duración del award sobre todo) y siempre responde lo mismo para los mismos datos.

## Antes de la próxima sesión

**Lectura:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://towardsdatascience.com/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc/), Towards Data Science.

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

Lo que haría falta saber de cada corrida: qué versión exacta de los datos usó cada uno (por ejemplo un hash del archivo), cómo dividió entrenamiento y prueba (semilla o fecha de corte, y el tamaño de la prueba), todos los hiperparámetros incluido el `random_state`, el commit del código de preparación y las versiones de las librerías. Si todo coincide y el error no, el problema es otro; si algo no coincide, ya sé por dónde empezar. En el caso de los taxis la diferencia vendría de la semilla de la división.
