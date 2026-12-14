# Semana 10, Sesión 1: Entrenamiento y comparación de modelos I: línea base y ensamblajes

> Objetivo de la sesión: entrenar un modelo de línea base y un modelo de ensamblaje sobre los datos preparados de tu proyecto, y aplicar regularización cuando el modelo se sobreajusta, sin derivar la matemática del descenso de gradiente.

**Lectura previa de esta sesión:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

**Referencia de esta sesión:** [Ensemble methods (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/ensemble.html).

## Requisitos antes de esta sesión

Nada nuevo que instalar: todo lo de hoy está en scikit-learn, que ya usaste la sesión pasada. Ten a mano el script `pipeline_proyecto.py` de tu proyecto, de la Semana 9, Sesión 2.

Los laboratorios de hoy son notebooks: entrenar y comparar modelos es experimentar, y en un notebook vuelves a correr solo el modelo que cambiaste, sin reentrenar los demás. La preparación no se copia en el notebook: se importa del script, para que todos los modelos usen exactamente la misma.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es un ensamblaje, y en qué se diferencian bagging y boosting en la forma de combinar sus modelos?**

Un ensamblaje es un conjunto de modelos (el artículo los llama miembros o estimadores) cuyas predicciones se combinan en una sola. En bagging cada miembro se entrena por separado con una muestra aleatoria con reemplazo de los datos y las predicciones se promedian o se votan; el bosque aleatorio es de esta familia. En boosting los miembros se entrenan en serie: cada uno nuevo depende de cómo le fue al conjunto hasta ese momento, y el desempeño de cada miembro define cuánto pesa en la combinación.

**¿Por qué un promedio de muchos árboles puede equivocarse menos que el mejor de esos árboles por separado?**

Porque los errores de cada árbol van en direcciones distintas y al promediar se cancelan en parte: baja la varianza. El artículo lo compara con la sabiduría de las multitudes (la mediana de 787 personas adivinando el peso de una vaca quedó a menos de 1 % del real). Para que funcione los árboles tienen que ser distintos entre sí; si todos votaran igual, el conjunto no sería mejor que uno.

## Pregunta de apertura

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

Que está sobreajustado: aprendió los datos de entrenamiento con todo y su ruido y por eso no generaliza a datos nuevos. La señal es justo esa brecha entre el error de entrenamiento y el de prueba.

## Ejercicio 1: línea base, un árbol y un bosque

Notebook: [`starter/ejercicio1_linea_base_y_ensamblaje.ipynb`](./starter/ejercicio1_linea_base_y_ensamblaje.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), el mismo de la sesión pasada. La preparación de la Semana 9 está en [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py) y el notebook la importa. Ya trae una función `evaluar` que entrena cada modelo, mide el error absoluto medio en entrenamiento y en prueba, y lo registra en una tabla. Los 4 `TODO` son los modelos, cada uno en su celda. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** la línea base predice siempre la mediana de la tarifa. ¿Cuánto esperas que se equivoque en promedio? ¿Para qué sirve un modelo que no usa ninguna columna?

Espero que se equivoque mucho, porque siempre responde lo mismo. En el notebook salió 12.53 dólares en prueba (13.20 en entrenamiento). Sirve como punto de comparación: cualquier modelo que no baje de ese error no aprendió nada de las columnas, y también muestra si el problema es difícil o fácil.

**Respuesta 2 (TODO 2):** un árbol sin límite puede seguir partiendo los datos hasta dejar un viaje por hoja. ¿Qué error esperas en entrenamiento, y qué esperas en prueba?

En entrenamiento casi cero, porque con una hoja por viaje se memoriza todo; en prueba, bastante peor. Salió 0.0029 en entrenamiento y 1.7017 en prueba, o sea una brecha de 1.70.

**Respuesta 3 (TODO 3 y 4):** ¿qué esperas que pase con la brecha entre entrenamiento y prueba al limitar la profundidad? ¿Y con 200 árboles promediados?

Al limitar la profundidad la brecha baja bastante: con `max_depth=8` quedó en 0.26 (entrenamiento 1.0098, prueba 1.2728) y el error en prueba mejora respecto del árbol sin límite (de 1.70 a 1.27). Con 200 árboles promediados la brecha es de 0.83 (0.4739 contra 1.3016): el bosque sigue ajustando muy bien el entrenamiento, pero su error en prueba es mucho mejor que el de un solo árbol sin límite.

**Lo que confirmó la tabla, TODO por TODO:**

| Modelo | Entrenamiento | Prueba | Brecha |
|---|---|---|---|
| línea base | 13.1998 | 12.5308 | -0.6690 |
| árbol sin límite | 0.0029 | 1.7017 | 1.6988 |
| árbol `max_depth=8` | 1.0098 | 1.2728 | 0.2630 |
| bosque aleatorio (200) | 0.4739 | 1.3016 | 0.8276 |

## Ejercicio 2: regularizar una regresión que se sobreajusta

Solo o en pareja. Notebook: [`starter/ejercicio2_regularizacion.ipynb`](./starter/ejercicio2_regularizacion.ipynb), sobre el mismo `viajes_features.csv` y con la misma preparación importada. Mismo esqueleto del Ejercicio 1; `evaluar` acepta además `grado_interacciones=3`, que agrega como columnas todos los productos entre columnas hasta grado 3. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿cuántas columnas recibe la regresión con interacciones de grado 3, y cuántas filas de entrenamiento hay? ¿Qué tiene que ver esa comparación con el error en prueba que obtuviste?

Recibe 3 275 columnas, y hay solo 2 380 filas de entrenamiento: tiene más columnas que datos, así que puede ajustar el entrenamiento casi a la perfección (error 0.9274) y en prueba se desbarata: el error salió del orden de miles de millones de dólares (2.3 mil millones en mi corrida; el número exacto cambia de una máquina a otra, lo que importa es el orden de magnitud).

**Respuesta 2:** ¿qué cambió entre `lineal grado 3` y `ridge grado 3` en el error de entrenamiento, y qué cambió en el de prueba? ¿Por qué Ridge empeora un poco en entrenamiento?

En entrenamiento el error sube de 0.9274 a 1.0272 y en prueba baja de miles de millones a 1.3209. Ridge castiga los coeficientes grandes, así que ya no puede ajustarse tan fino al entrenamiento y por eso empeora un poco ahí; a cambio generaliza.

**Respuesta 3:** ¿qué modelo quedó mejor en prueba? ¿Cuánto mejor que la línea base?

El gradient boosting, con 1.2754 de error en prueba. La línea base tiene 12.5308, así que el gradient boosting se equivoca 11.26 dólares menos en promedio, un 90 % menos de error.

**Si terminas antes:** la brecha de la línea base es negativa (se equivoca menos en prueba que en entrenamiento). ¿Cómo puede pasar eso con un modelo que no aprende nada?

Porque el error se mide sobre conjuntos distintos. La línea base no aprende nada: siempre responde la mediana de entrenamiento, así que no hay sobreajuste que explique la brecha. Pasa que los 595 viajes de prueba están en promedio más cerca de esa mediana que los 2 380 de entrenamiento, por azar de la división. Sirve de aviso: una diferencia de este tamaño entre entrenamiento y prueba puede venir de la muestra y no del modelo.

## Ejercicio 3: los primeros modelos de tu proyecto

Usa tu pipeline de la Semana 9, Sesión 2, con la misma división de entrenamiento y prueba. Esta vez no hay plantilla: escribe el notebook tú.

### Entregable 1: `modelos_proyecto.ipynb`

Un notebook, en la misma carpeta que tu `pipeline_proyecto.py` (`psets/proyecto/modelado/`), que importe de ahí la preparación y la división (`from pipeline_proyecto import cargar_y_dividir, construir_preparacion`) en vez de copiarlas, y que entrene:

- Una línea base. Elige la que corresponde a tu problema y justifícala abajo: `DummyRegressor` o `DummyClassifier`, o una regla del dominio (por ejemplo, "mañana igual que hoy" si predices una serie en el tiempo).
- Un modelo lineal (`Ridge` si es regresión, `LogisticRegression` si es clasificación), con la regularización que haga falta.
- Un ensamblaje (`RandomForestRegressor`, `GradientBoostingRegressor` o sus versiones `Classifier`).

### Entregable 2: `resultados_proyecto.csv`

Una fila por modelo, con la métrica de tu proyecto en entrenamiento y en prueba, la brecha y los segundos de entrenamiento, escrita por el notebook. Antes de hacer commit, reinicia el kernel y corre todo: la tabla tiene que salir de una corrida completa, no de celdas corridas en momentos distintos.

### Entregable 3: respuestas

**¿Cuál es tu línea base, y por qué esa y no otra?**

La línea base es la mediana del `log10(monto)` de los awards de entrenamiento, es decir, siempre predice el monto típico (unos 510 000 dólares) sin mirar ninguna columna. La elegí porque en este problema no hay una regla del dominio sencilla que la reemplace, y es lo que haría alguien que solo conoce el monto típico. Su error en prueba es 0.3964, equivalente a equivocarse por un factor de 2.49.

**¿Alguno de tus modelos se sobreajusta? Muestra la evidencia con números de tu tabla.**

Sí. El bosque aleatorio: 0.2348 en entrenamiento contra 0.3116 en prueba (brecha de 0.077). El más extremo es la regresión lineal sin regularizar: en entrenamiento va bien (0.3668), pero en prueba su error es del orden de 10^10 porque 9 de los 2 477 awards de prueba tienen un funder que no estaba en entrenamiento, y con los coeficientes disparados (hasta 2 x 10^13) la predicción se descontrola. Sin esos 9 awards su error es 0.3232. El gradient boosting y Ridge no se sobreajustan: su brecha es negativa (-0.019 y -0.046), igual que la de la línea base (-0.082), porque los awards de 2020 en adelante varían menos en monto que los anteriores (desviación de 0.57 contra 0.66 en log10).

**¿Qué regularización aplicaste (o por qué no hizo falta), y qué cambió en la tabla?**

Con Ridge: la regresión lineal pasó de un error de 10^10 en prueba a 0.3232 con `alpha=1` y a 0.3227 con `alpha=10`, así que `alpha=10` quedó apenas mejor. En el bosque, limitar las hojas (`min_samples_leaf=5`) bajó la brecha de 0.077 a 0.008 y mejoró la prueba de 0.3116 a 0.2952. El gradient boosting no necesitó nada más que sus valores por defecto: no se sobreajusta.

**¿Cuánto mejora tu mejor modelo a la línea base?**

El mejor modelo es el gradient boosting, con 0.2947 en prueba contra 0.3964 de la línea base. Es 0.10 menos en log10, o 26 % menos de error: pasa de equivocarse por un factor de 2.49 a un factor de 1.97. Es una mejora real pero modesta: el bosque con `min_samples_leaf=5` (0.2952) es prácticamente igual, y todavía queda bastante error sin explicar: el texto del award casi no existe (hallazgo de la Semana 8) y las columnas disponibles son pocas.

## Antes de la próxima sesión

**Lectura:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

Además del error mediría: el costo por predicción y por mes (el ensamblaje y la red corren en mi servidor; el LLM se paga por token), el tiempo de entrenamiento y la latencia de cada respuesta, si da el mismo resultado cada vez que se le pregunta lo mismo, si puedo explicar por qué dio una tarifa (importa para mostrársela a un conductor o a un pasajero que reclama), y qué tan fácil es mantenerlo cuando cambian los datos. El artículo de Neural Concept dice que el aprendizaje automático clásico trabaja bien con datos estructurados y se puede interpretar, y que los LLM necesitan muchos más recursos y pueden alucinar.
