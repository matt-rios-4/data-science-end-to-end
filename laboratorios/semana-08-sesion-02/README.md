# Semana 8, Sesión 2: Exploración y visualización de datos

> Objetivo de la sesión: explorar el dataset de tu proyecto con estadística descriptiva y visualizaciones para identificar patrones, outliers y supuestos que romperían un modelo antes de entrenarlo.

**Lectura previa de esta sesión:** ["A Data Scientist's Essential Guide to Exploratory Data Analysis"](https://towardsdatascience.com/a-data-scientists-essential-guide-to-exploratory-data-analysis-25637eee0cf6/), Towards Data Science.

**Referencia de esta sesión:** [Machine Learning Zoomcamp, Módulo 1 (DataTalksClub)](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Requisitos antes de esta sesión

pandas y matplotlib ya vienen en el Codespace. En tu laptop, instálalos con `pip install -r requirements.txt` desde la raíz del repositorio. Verifica con:

```
python3 -c "import matplotlib; print(matplotlib.__version__)"
```

Los laboratorios de hoy son notebooks de Jupyter, como el diagnóstico de la Semana 4: cada gráfico aparece debajo de la celda que lo dibuja. Una exploración se lee para decidir qué hacer con los datos; por eso va en un notebook y no en un script.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué preguntas responde la exploración de datos antes de entrenar cualquier modelo?**

Que el EDA sirve para conocer los datos antes de modelar: cuántas observaciones y variables hay, de qué tipo son, cuántos datos faltan o están duplicados, cómo se comporta cada variable, qué relaciones hay entre ellas y qué problemas de calidad tienen (faltantes, duplicados, ceros, desbalance, variables muy correlacionadas).

**El artículo distingue la exploración de una sola variable de la exploración de la relación entre dos. ¿Qué herramienta propone para cada una?**

Para una variable propone estadísticas descriptivas y su distribución: histograma si es numérica, y tabla de frecuencias con gráfico de barras si es categórica. Para la relación entre dos variables propone gráficos de interacción (dispersión entre pares) y correlaciones, con matriz o mapa de calor. El artículo usa Spearman para numérica contra numérica y Cramér's V para las categóricas.

## Pregunta de apertura

Entrenas un modelo que predice la tarifa de un viaje en taxi. Sin que lo sepas, 15 de los 3000 viajes tienen una tarifa de 999.99 por un error de captura. ¿Qué le pasa al modelo? ¿Lo notarías mirando solo su resultado final?

El modelo aprendería con datos falsos. Esos 15 viajes suben el promedio de la tarifa de 26.52 a 31.39 y tiran la recta hacia arriba, así que el modelo sobreestimaría las tarifas. Mirando solo el resultado final, por ejemplo el error del modelo, probablemente no lo notaría, porque son el 0,5 % de las filas. Se ve con `describe()` o un boxplot.

## Ejercicio 1: resumen, distribución y atípicos

Notebook: [`starter/ejercicio1_explorar.ipynb`](./starter/ejercicio1_explorar.ipynb), sobre [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv): 3000 viajes en taxi de Nueva York, con fecha y hora de inicio, zona de origen y de destino, distancia, duración, pasajeros, método de pago, tarifa y propina. Ya lee el archivo y arma los gráficos; faltan 4 `TODO`. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1), antes de ver la solución:** en `describe()`, ¿qué dos valores de la tabla te harían sospechar de un error sin necesidad de graficar nada?

El máximo de `tarifa`, que es 999.99 y está muy lejos del percentil 75 (32.55), y el mínimo de `duracion_min`, que es -74. Una duración no puede ser negativa.

**Respuesta 2 (TODO 2):** mira el histograma después del TODO 2. ¿Por qué casi todo el histograma queda comprimido a la izquierda?

No. El IQR marca 334 viajes (límite superior de 60.40 USD) pero solo 15 son el error de 999.99. Otros 302 tienen tarifa de exactamente 70.00, que es la tarifa fija de JFK, y los 17 restantes son viajes largos de 19 a 24 km. Para averiguarlo cruzo los atípicos con zona de origen, destino y distancia: 320 de los 334 pasan por JFK.

**Respuesta 3 (TODO 3 y 4):** la regla del IQR marca más de 300 viajes con tarifa atípica. ¿Esperas que todos sean errores? ¿Cómo lo averiguarías?

El script está en `starter/EDA.py`. El dataset tiene 3000 filas y 10 columnas, con 120 pasajeros y 60 métodos de pago vacíos. Encontré 15 viajes con tarifa 999.99 y 10 con duración negativa (el mínimo es -74). El IQR marca 334 atípicos de tarifa, pero solo esos 15 son errores. Las figuras quedan en `starter/figures/`.


## Ejercicio 2: relaciones entre variables

Solo o en pareja. Notebook: [`starter/ejercicio2_relaciones.ipynb`](./starter/ejercicio2_relaciones.ipynb), sobre el mismo `viajes_taxi.csv`. Quita solo los errores que el Ejercicio 1 ya confirmó y completa los 5 `TODO`: dispersión de distancia contra tarifa, propina por método de pago, correlaciones con la tarifa, y pasajeros vacíos o en 0. La última celda imprime una comprobación por TODO: completa los 5 hasta que todas digan `OK`.

**Hallazgo 1: qué muestra el gráfico de distancia contra tarifa, además de la tendencia general.**

Además de la tendencia (tarifa = 6.12 + 2.42 por km, correlación de 0.96), hay 67 viajes a más de 3 desviaciones de la recta. 29 salen de JFK y 28 llegan a JFK, y todos cuestan 70 sin importar si son 17 o 37 km, por eso se ve una línea horizontal. También hay viajes con distancia 0 y tarifa de unos 30 USD, que parecen distancias faltantes guardadas como 0.

**Hallazgo 2: qué pasa con la propina según el método de pago, y si crees que describe a los pasajeros o al sistema que registra los datos.**

Los 888 viajes en efectivo tienen propina 0, mientras que con tarjeta el promedio es 4.73 y ninguno de los 2027 viajes tiene propina 0. Creo que eso describe al sistema que registra y no a los pasajeros, porque es raro que nadie deje propina en efectivo; lo más probable es que no se registre.

**Hallazgo 3: la duración tiene una correlación con la tarifa tan alta como la distancia. Si el modelo tiene que estimar la tarifa en el momento en que alguien pide el taxi, ¿puede usar la duración?**

No. La duración correlaciona 0.956 con la tarifa, pero solo se conoce cuando termina el viaje, no cuando alguien lo pide. Si el modelo la usara se vería muy bien en la evaluación y no serviría en la práctica. Además es casi lo mismo que la distancia (correlación de 0.93 entre las dos), así que casi no agrega información.

## Ejercicio 3: explora el dataset de tu proyecto

Usa el archivo que tu pipeline de la Semana 7 deja listo para modelar. Copia la plantilla [`plantilla-eda/explorar_proyecto.ipynb`](./plantilla-eda/explorar_proyecto.ipynb) a `psets/proyecto/modelado/`: el notebook es tu entregable, con el código, lo que mostró y lo que concluyes en el mismo lugar.

### Paso 1: resumen y variable objetivo (5 minutos)

Reemplaza la ruta del archivo y el nombre de la columna que tu modelo va a predecir. Corre los pasos 1 a 3.

Usé la OBT de GrantMatch (la tabla `OBT.OBT_AWARD_WORK` de Snowflake), guardada en `datos_proyecto/obt_award_work_full.csv`. Tiene 261 633 filas y 56 columnas, una por cada publicación financiada por un award, con 203 173 awards distintos. Como `label` vale 1 en todas las filas, elegí como objetivo `amount_usd`, el monto del award. Solo 9 613 awards (4,7 %) tienen ese valor. Entre las columnas más vacías están `is_global_south` (100 %), `award_domain_name` (97 %), `duration_days` (85 %) y `award_title` (83 %). El IQR marca 1 464 awards atípicos (15,2 %). La salida completa está en `plantilla-eda/salida_eda.txt`.

### Paso 2: relaciones (10 minutos)

Completa los pasos 4 y 5: la relación entre tu objetivo y la variable que esperas que más influya, y las consultas que confirman lo que encuentres.

El script es `plantilla-eda/explorar_proyecto.py` y guarda 8 figuras en `plantilla-eda/figuras/`. En la dispersión de duración contra monto (escala log) la correlación de Spearman es 0.49: a mayor duración, mayor monto. Por funder, la mediana del monto es 450 000 USD en NSF, 500 000 en NIH, 2.0 M en DOE y 5.1 M en CDC. También consulté los faltantes de monto por funder, las monedas y cuántas veces se repite cada award.


### Paso 3: tres hallazgos que afectarían el modelado (10 minutos)

En el paso 5 del notebook, para cada hallazgo: una celda de código con el número o el gráfico que lo confirma, y debajo, en la celda de texto, qué encontraste y qué cambia en el modelo por su causa (una fila que quitas, una columna que no puedes usar, una variable que hay que transformar). Antes de hacer commit, reinicia el kernel y corre todo.

**Ruta de tu notebook de exploración en tu fork:**

Hallazgo 1: casi no hay montos y faltan según el funder. Solo 9 613 de 203 173 awards (4,7 %) traen `amount_usd`. NSF casi siempre lo informa (le falta en 11 %), a NIH le falta en 87 % y a NCI, NHLBI, JSPS, NSFC y DFG en 100 %. Además 25 674 awards traen el monto en otra moneda (EUR, CNY, JPY, GBP) y quedan sin `amount_usd`. Un modelo del monto se entrenaría casi solo con NSF y NIH y no funcionaría para los funders que no lo publican, así que habría que convertir las monedas o medir el error por funder.

**Hallazgo 2:**

Hallazgo 2: el monto tiene una cola muy larga. La mediana es 511 073 USD y el promedio 3 858 730; la asimetría es 26.4 y en log10 baja a 0.61. Hay awards de hasta USD 1 196 millones (DOE y Office of Science) que no parecen errores, y 3 montos de 1000 USD o menos que sí lo parecen (2 de ellos de 10 USD o menos). Por eso conviene predecir el log10 del monto, quitar los montos de 1 USD o menos y no medir el error en dólares, porque unos pocos awards enormes dominarían.

**Hallazgo 3:**

Hallazgo 3: cada award se repite una vez por publicación. Hay 203 173 awards para 261 633 filas. El 89,7 % de los awards aparece una sola vez, pero uno aparece 966 veces y los 714 awards con más de 10 publicaciones suman el 9,1 % de las filas. Para modelar el monto hay que usar una fila por award y dividir entrenamiento y prueba por award o por fecha; si no, el mismo award quedaría en los dos lados. Además `label` es 1 en todas las filas, o sea que no hay ejemplos negativos, y el 87 % de las filas no tiene descripción del award.

## Antes de la próxima sesión

**Lectura:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

La tarifa fija de JFK y la hora del día no existen como columnas del dataset de taxis. ¿Cómo le darías esa información a un modelo?

Con columnas nuevas calculadas a partir de las que ya existen. De la fecha saco la hora, una bandera de hora pico y `hora_sin` y `hora_cos` para que las 23 h y las 0 h queden cerca. Para la tarifa fija de JFK creo una columna `es_tarifa_fija` que vale 1 cuando el viaje va entre JFK y una zona de Manhattan, en cualquier sentido.
