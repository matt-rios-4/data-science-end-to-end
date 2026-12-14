# Semana 11, Sesión 1: Gestión y trazabilidad de experimentos: eligiendo el modelo ganador con evidencia

> Objetivo de la sesión: registrar de forma trazable los parámetros, métricas y artefactos de las corridas de entrenamiento de las dos sesiones anteriores, y elegir el modelo final de tu proyecto con esa evidencia.

**Lectura previa de esta sesión:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://towardsdatascience.com/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc/), Towards Data Science.

**Referencia de esta sesión:** [ML Experiment Tracking (documentación oficial de MLflow)](https://mlflow.org/docs/latest/ml/tracking/).

## Requisitos antes de esta sesión

Hoy se agrega una herramienta: MLflow, que registra cada corrida de entrenamiento. Como en un equipo de datos, el registro vive en un servidor de seguimiento (tracking server), no en tu notebook: el Codespace levanta uno en el puerto 5050 cada vez que inicia, y los notebooks lo encuentran por la variable de entorno `MLFLOW_TRACKING_URI`.

Si tu Codespace se creó antes de esta sesión, sincroniza tu fork y reconstruye el contenedor (`Ctrl+Shift+P` o `Cmd+Shift+P` → "Codespaces: Rebuild Container"; en tu laptop, "Dev Containers: Rebuild Container"). Reconstruir instala MLflow y configura el servidor; tus archivos no se pierden. Al terminar, comprueba desde una terminal:

```
bash .devcontainer/verificar.sh
```

Las últimas líneas deben decir `mlflow, version 2.17.2` y `servidor de MLflow: responde en http://127.0.0.1:5050`. Si el servidor no responde (por ejemplo, después de detener y volver a abrir el Codespace sin que arranque), levántalo a mano con `bash .devcontainer/mlflow-server.sh`.

La interfaz de MLflow se abre desde la pestaña **Ports** de VS Code: el puerto 5050, "MLflow (Semana 11)", con el ícono del globo. Ahí ves cada experimento, sus corridas, y puedes compararlas lado a lado.

Los laboratorios de hoy son notebooks, como los de la Semana 10, y la preparación se importa de `preparacion_taxis.py`. El registro (la base de datos del servidor y los modelos guardados) queda en la carpeta `.mlflow/` de la raíz del repositorio, que no se sube (está en `.gitignore`): lo que entregas es el notebook y la tabla de corridas que exporta.

**Si trabajas en tu laptop sin el contenedor (Opción B del README):** instala con `pip install -r requirements.txt` y, en una terminal aparte desde la raíz de tu fork, levanta el mismo servidor con `mlflow server --backend-store-uri sqlite:///.mlflow/mlflow.db --artifacts-destination .mlflow/artefactos --port 5050`. Antes de abrir los notebooks, define la variable `MLFLOW_TRACKING_URI=http://127.0.0.1:5050`. Sin esa variable, MLflow guarda el registro en una carpeta `mlruns` al lado de cada notebook, sin servidor: los notebooks también funcionan, pero cada carpeta tiene su propio registro.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué tres cosas hay que versionar en un proyecto de machine learning, y con qué herramienta versiona el autor cada una?**

Tres: el código, los datos y el modelo. El autor versiona el código con Git, los datos con DVC (Data Version Control, que trabaja encima de un repositorio de Git) y el modelo con MLflow.

**¿Por qué no alcanza con Git para versionar los datos?**

Git está hecho para código y archivos de texto que cambian línea por línea. Un conjunto de datos suele ser grande, y Git guardaría una copia completa por cada versión: el repositorio crece sin control, GitHub rechaza archivos de más de 100 MB y el diff de un CSV enorme no se puede leer. DVC versiona los datos aparte del código y en Git deja solo un archivo pequeño que apunta a la versión exacta de los datos.

## Pregunta de apertura

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

Tendría que saber, de cada corrida, con qué versión exacta de los datos se entrenó (por ejemplo un hash del archivo), cómo se dividió entrenamiento y prueba (semilla o fecha de corte, y el tamaño de la prueba), todos los hiperparámetros incluido el `random_state`, el commit del código de preparación y las versiones de las librerías. Si todo eso coincide y el error no, el problema es otro. Si algo no coincide, ya sé por dónde empezar. En el Ejercicio 1 la diferencia sale de la división.

## Ejercicio 1: registrar cada corrida con MLflow

Notebook: [`starter/ejercicio1_registrar_corridas.ipynb`](./starter/ejercicio1_registrar_corridas.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Entrena el bosque y el gradient boosting de la Semana 10, y después la corrida de un compañero. Los 4 `TODO` son el registro. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (antes de los TODO):** sin resolver, el notebook entrena los tres modelos e imprime sus errores. ¿Cuál de los dos gradient boosting tiene razón? ¿Qué parte de la salida te permite saberlo, y qué parte no?

Los dos. Sin resolver, el notebook imprime `gradient boosting division 42 ... prueba 1.2754` y `gradient boosting division 7 ... prueba 1.1867`: es el mismo modelo con los mismos hiperparámetros sobre el mismo CSV, medido en dos conjuntos de prueba distintos de 595 viajes. Ninguno se equivocó. Lo que me permite saberlo es que cada línea imprime la semilla de la división. Lo que no me permite: la salida no dice los hiperparámetros ni qué archivo de datos usó cada uno, y nada queda guardado, porque al reiniciar el kernel esos números desaparecen (la última celda dice que todavía no existe el experimento `tarifa-taxis`).

**Respuesta 2 (TODO 2 y 3):** de todo lo que se puede registrar de una corrida, ¿qué crees que explica la diferencia entre los dos gradient boosting? ¿Qué parámetro esperas ver distinto en la tabla del paso 5?

La división. Los dos gradient boosting tienen el mismo `random_state=42`, los mismos hiperparámetros por defecto y leen el mismo archivo, así que espero ver distinta solo la `semilla_division` (42 contra 7), con la misma `huella_datos` y el mismo `n_estimators` (100). Es lo que salió en la tabla del paso 5.

**Respuesta 3 (TODO 4):** el registro ya tiene los parámetros y las métricas. ¿Para qué guardar además el modelo entrenado?

Porque los parámetros dicen cómo se entrenó, pero no son el modelo. Volver a entrenar puede no dar exactamente lo mismo (otra versión de scikit-learn, otro orden de filas). El artefacto es el objeto exacto que produjo el número registrado, con la preparación ya aprendida adentro (medianas, escala, categorías del one-hot): lo puedo cargar y predecir sin reentrenar, y comprobar que reproduce la métrica, como en el paso 5 del Ejercicio 2.

**Lo que mostró la tabla del paso 5:**

| Corrida | Semilla de la división | Huella de los datos | `n_estimators` | Error en prueba | Segundos |
|---|---|---|---|---|---|
| gradient boosting | 7 | `cc636c7813cf` | 100 | 1.1867 | 0.31 |
| gradient boosting | 42 | `cc636c7813cf` | 100 | 1.2754 | 0.36 |
| bosque aleatorio | 42 | `cc636c7813cf` | 200 | 1.3016 | 2.56 |

La huella es la misma en las tres corridas, así que los datos no cambiaron. Entre los dos gradient boosting solo cambia la semilla, y con ella el error en prueba se mueve 0.09 dólares. Con la semilla 42 el gradient boosting le gana al bosque por 0.03, menos que esa variación.

## Ejercicio 2: comparar con evidencia y elegir

Solo o en pareja. Notebook: [`starter/ejercicio2_comparar_y_elegir.ipynb`](./starter/ejercicio2_comparar_y_elegir.ipynb), sobre el mismo `viajes_features.csv`. Mismo esqueleto del Ejercicio 1, con los cinco modelos de la Semana 10 en un experimento propio. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿qué modelo quedó primero en el registro, y por cuánto le gana al segundo?

La red neuronal, con 1.1695 dólares de error en prueba. Le gana al gradient boosting (1.2754) por 0.106 dólares, un 8 %. Después vienen el bosque aleatorio (1.3016), Ridge (2.5565) y la línea base (12.5308). Es el mismo orden de la Semana 10, pero ahora leído del registro con `search_runs` y no de una tabla en memoria.

**Respuesta 2:** el paso 5 carga el modelo ganador desde el registro y vuelve a calcular su error. ¿Qué te garantiza que coincida con el número registrado? ¿Qué no te garantiza sobre ese modelo?

Que coincidan (1.169505229635501 registrado y reproducido) garantiza que el artefacto guardado es el modelo que produjo ese número, que se guardó y cargó bien, y que estoy midiendo sobre los mismos 595 viajes. No garantiza que sea el mejor modelo ni que vaya a tener ese error con viajes nuevos: es una sola división, y el Ejercicio 1 mostró que cambiar la semilla mueve el error del gradient boosting casi lo mismo que la ventaja de la red. Además elegí el ganador mirando el mismo conjunto con que lo mido, así que el número es algo optimista.

**Respuesta 3:** si mañana alguien cambia una fila de `viajes_features.csv` y vuelve a entrenar, ¿cómo lo notarías mirando solo el registro?

Por `params.huella_datos`: cambiar un solo byte del CSV cambia el hash, así que las corridas nuevas tendrían una huella distinta de `cc636c7813cf`. Si agregan o borran filas, también cambia `filas_entrenamiento`. Filtrando el registro por huella se ve qué corridas usaron cada versión de los datos y que sus errores no se pueden comparar directamente.

**Si terminas antes:** abre la interfaz de MLflow (pestaña **Ports**, puerto 5050), entra al experimento `tarifa-taxis-comparacion`, selecciona las cinco corridas y compáralas lado a lado con **Compare**. Además del error, ¿qué te dice el registro de la red neuronal que no te diría una tabla escrita a mano?

Todos sus hiperparámetros, incluidos los que no escribí: `hidden_layer_sizes=(64,)` y `max_iter=1000`, pero también `solver=adam`, `activation=relu`, `alpha=0.0001`, `learning_rate_init=0.001` y `batch_size=auto`. Una tabla a mano diría solo "red neuronal". También registra que tardó unos 3 s en entrenar contra 0.4 s del gradient boosting (siete veces más), que su brecha entre entrenamiento y prueba es chica (1.088 contra 1.170), con qué datos y cuántas filas se entrenó, y quién la corrió. Y tiene guardado el modelo para cargarlo.

## Ejercicio 3: el registro de tu proyecto

Usa tu `pipeline_proyecto.py` y los modelos que entrenaste en las dos sesiones de la Semana 10. Esta vez no hay plantilla.

### Entregable 1: `experimentos_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que importe de ahí la preparación y la división y registre en MLflow, en un experimento con el nombre de tu proyecto, una corrida por cada modelo de la Semana 10 (línea base, modelo lineal, ensamblaje, red neuronal). Cada corrida registra:

- Los hiperparámetros del modelo.
- Cómo se dividieron los datos (la semilla, o la fecha de corte si divides por fecha) y la huella del archivo de datos.
- La métrica de tu proyecto en entrenamiento y en prueba, y los segundos de entrenamiento.
- El pipeline entrenado, como artefacto.

Al final, el notebook marca la corrida que eliges como final (`candidato` = `final`), carga su modelo desde el registro y comprueba que reproduce la métrica registrada.

### Entregable 2: `corridas_proyecto.csv`

La tabla de corridas de tu experimento, exportada con `mlflow.search_runs(...).to_csv("corridas_proyecto.csv", index=False)` desde el mismo notebook. Antes de hacer commit, borra las corridas de prueba del experimento de tu proyecto (en la interfaz de MLflow: selecciónalas y **Delete**), reinicia el kernel y corre todo: la tabla tiene que salir de una corrida completa.

### Entregable 3: la decisión

**¿Qué modelo elegiste como final? Escribe su `run_id` y los números del registro que sostienen la decisión.**

**Gradient boosting**, `run_id` **`1487b963b9c6419189ecf8e5e4307a4b`**, en el experimento `grantmatch` (etiqueta `candidato` = `final`). El error está en log10 del monto: 0.30 equivale a equivocarse por un factor de 2.

| Corrida | Error log10 entrenamiento | Error log10 prueba | Factor en prueba | Segundos |
|---|---|---|---|---|
| **gradient boosting** | 0.3139 | **0.2947** | 1.97 | 0.84 |
| bosque `min_samples_leaf=5` | 0.2871 | 0.2952 | 1.97 | 2.70 |
| red neuronal (32) | 0.3226 | 0.2971 | 1.98 | 4.81 |
| bosque aleatorio | 0.2348 | 0.3116 | 2.05 | 3.76 |
| ridge `alpha=10` | 0.3689 | 0.3227 | 2.10 | 0.05 |
| línea base (mediana) | 0.4782 | 0.3964 | 2.49 | 0.03 |

Gana por muy poco: el bosque con hojas mínimas y la red quedan a 0.0005 y 0.0024, que con una sola división (2 477 awards de prueba, por fecha) no se pueden distinguir. Lo elegí por desempate: tiene el menor error, no se sobreajusta (su error en prueba es menor que en entrenamiento), entrena en menos de un segundo y se puede explicar con las importancias de las columnas. Lo que sí es claro es la distancia con la línea base: de un factor de 2.49 a 1.97.

**Si otra persona clona tu repositorio, ¿qué necesita para obtener exactamente el mismo número? ¿Qué de eso quedó registrado en MLflow y qué no?**

Necesita:

1. **Los mismos datos:** `awards_features.csv`, con huella `e4d55f3cd122` (está en el repositorio, en `laboratorios/semana-09-sesion-01/plantilla-features/`).
2. **El mismo código:** `pipeline_proyecto.py` y el notebook `experimentos_proyecto.ipynb`.
3. **La misma división:** el corte en 2020-01-01. Es por fecha, así que no depende de ninguna semilla.
4. **Los mismos hiperparámetros y `random_state=42`.**
5. **Las mismas versiones de las librerías** (las de `requirements.txt`, con scikit-learn 1.5.2): otra versión puede mover el número.

**Quedó registrado en MLflow:** los hiperparámetros completos, la fecha de corte, las filas de entrenamiento y prueba, la huella de los datos, las métricas y los segundos, y el modelo entrenado, junto con las dependencias con que se guardó.

**No quedó registrado:**

- **Los datos.** MLflow guarda la huella, no el archivo: si alguien cambia el CSV, el registro avisa que no coincide, pero no permite recuperarlo (para eso estaría DVC).
- **El código en ese momento.** No se guardó el commit de Git de la corrida, así que no sé qué versión del notebook la produjo.
- **Cómo se construyó la OBT** desde las fuentes (Semanas 7 y 8).
- **El registro mismo.** La base de MLflow vive en `.mlflow/`, que está en `.gitignore`: quien clone el repositorio solo ve `corridas_proyecto.csv`, no puede abrir las corridas ni cargar los modelos. Tiene que correr el notebook con su propio servidor y comparar contra ese CSV.

## Antes de la próxima sesión

**Lectura:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://towardsdatascience.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), Towards Data Science.

Hoy elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

Bastante, comparado con las diferencias entre modelos. El Ejercicio 1 lo midió sin buscarlo: el mismo gradient boosting dio 1.2754 con la semilla 42 y 1.1867 con la 7. Esos 0.09 dólares son casi lo mismo que la ventaja de la red sobre el gradient boosting (0.106), con la que la elegí como ganadora. En el registro solo lo vi porque el Ejercicio 1 corrió a propósito una segunda división: cada corrida guarda un solo número, sin ninguna medida de cuánto varía, así que el registro hace parecer exacta una comparación que puede ser ruido. Para saberlo habría que repetir la evaluación con varias divisiones (validación cruzada) y mirar el promedio y la dispersión.
