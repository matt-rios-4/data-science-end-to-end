# Semana 12, Sesión 1: Patrones de despliegue: ¿batch u online?

> Objetivo de la sesión: elegir entre servir el modelo de tu proyecto en modalidad batch o en modalidad online, justificando la decisión según la latencia que exige el caso de uso propuesto, y proteger con pruebas automáticas, que corren en cada cambio, el código que lo sirve.

**Lectura previa de esta sesión:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 7 (despliegue de modelos y servicio de predicción).

## Requisitos antes de esta sesión

Hoy se agregan tres herramientas: joblib (guardar un modelo entrenado en un archivo), pytest (pruebas automáticas) y GitHub Actions (integración continua). Las librerías nuevas ya están en `requirements.txt`, junto con FastAPI para la sesión siguiente. Sincroniza tu fork y reconstruye el contenedor ("Rebuild Container"), como en la Semana 11. Comprueba desde una terminal:

```
bash .devcontainer/verificar.sh
```

Debe mostrar `pytest 8.3.3` y `fastapi 0.115.4`.

Los laboratorios de hoy son scripts, no notebooks: lo que producen corre sin nadie mirando. Cada ejercicio entrena primero su modelo con un script que ya viene completo (`entrenar.py`), que lo guarda en un archivo `.joblib` dentro de la carpeta del ejercicio. Ese archivo no se sube al repositorio (`*.joblib` está en `.gitignore`).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué distingue un sistema de predicción batch de uno online? Da un ejemplo de cada uno.**

Un sistema batch calcula las predicciones por adelantado, en un horario fijo (por ejemplo cada noche), y las guarda en una tabla que otros leen; uno online responde en el momento en que alguien lo pide. Ejemplo batch: la tarifa de los viajes reservados para mañana, calculada de noche. Ejemplo online: decidir si un pago es fraude mientras se cobra.

**¿Qué limitación tiene el sistema batch que el online resuelve, y qué cuesta resolverla?**

El batch solo puede predecir casos que se conocen de antemano y tiene la frescura de su última corrida: no responde a un caso nuevo ni a datos que cambiaron hace una hora. El online lo resuelve, pero cuesta más: un servicio siempre levantado, con latencia que cuidar, caídas que vigilar y el cálculo repetido de cada petición.

## Pregunta de apertura

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?

La tarifa de un viaje que el pasajero pide ahora no se puede calcular una noche antes para todos los casos posibles (hay demasiados orígenes, destinos y horas), así que tiene que responder en el momento, en un par de segundos. El fraude se decide al cobrar, en menos de un segundo. En cambio, los viajes reservados para mañana sí se pueden estimar de noche, porque se conocen de antemano.

## Ejercicio 1: la tarifa de los viajes programados, por lotes

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). La app permite reservar un viaje para el día siguiente. Cada noche, [`predecir_lote.py`](./starter/ejercicio1/predecir_lote.py) estima la tarifa de los 60 viajes reservados en [`viajes_programados.csv`](./starter/ejercicio1/viajes_programados.csv) con la red neuronal que elegiste en la Semana 11, y deja las estimaciones en una tabla que la app lee por la mañana. [`test_predecir_lote.py`](./starter/ejercicio1/test_predecir_lote.py) tiene sus pruebas. Los 5 `TODO`: cargar el modelo, estimar, armar la tabla de salida y dos pruebas.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python predecir_lote.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** sin resolver, `predecir_lote.py` escribe una tabla con una sola columna, y `pytest` dice `1 failed, 2 passed`. ¿Cómo pueden pasar dos pruebas si el script no estima ninguna tarifa?

Pasan porque dos de las pruebas solo revisan cosas que el script ya hace aunque no estime nada: que el archivo se escriba y que tenga una fila por viaje. La que falla es la que mira que exista la columna `tarifa_estimada`. Las pruebas pasan sin que el modelo funcione, así que un `pytest` en verde no prueba que se estime la tarifa.

**Respuesta 2 (TODO 1 y 2):** 4 de los 60 viajes no tienen pasajeros y 2 no tienen método de pago. ¿Esperas que el script falle en esos viajes, que los salte, o que les estime una tarifa? ¿Por qué?

Espero que el script no falle y que les estime una tarifa: el pipeline imputa los datos que faltan (la mediana para pasajeros, la categoría más frecuente o una categoría propia para el método de pago), así que la fila llega completa al modelo. Saltarlos dejaría reservas sin tarifa en la tabla.

**Respuesta 3 (TODO 3):** todas las filas de la tabla llevan la misma `version_modelo`. ¿Para qué guardarla en cada fila?

Para saber con qué modelo se estimó cada fila. Si se reentrena y cambia el modelo, la tabla mezcla estimaciones de versiones distintas; con la versión en cada fila se puede explicar un reclamo, comparar versiones y recalcular solo las filas de la versión descartada.

**Respuesta 4 (TODO 4 y 5):** antes de escribir las dos pruebas, ¿qué cambio en `predecir_lote.py` haría fallar la del `TODO 4`? ¿Y la del `TODO 5`?

Para el TODO 4, hacer que el script escriba un número distinto de filas que el de viajes (por ejemplo, descartar los viajes sin pasajeros) haría fallar la prueba de que hay una fila por viaje. Para el TODO 5, quitar o renombrar la columna `version_modelo` (o no guardarla) haría fallar la prueba que revisa que cada fila lleve la versión del modelo.

**Lo que mostró el lote:**

El lote estimó 60 tarifas con una sola `version_modelo` (`ed9a5828c8bc`). La tarifa más baja fue 4.67 y la más alta 70.26. Los cuatro viajes sin pasajeros recibieron tarifas de 17.58, 25.80, 29.88 y 33.94, es decir, el script los estimó con el valor imputado.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

Mi voto fue por la opción que dice que la tarifa de los viajes programados se puede calcular por lotes, porque los viajes se conocen de antemano y la decisión puede esperar hasta la mañana siguiente.

**Tu razonamiento:**

La acción que habilita (mostrar la tarifa de una reserva) no necesita una respuesta en milisegundos: un día de antelación alcanza. El batch es más barato y simple, y ninguna decisión mejora si la tarifa se calcula en el momento de reservar.

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

No cambié de voto. Mi pareja llegó a lo mismo: la latencia que tolera la acción es de horas, así que el lote es suficiente.

## Ejercicio 2: la cola de revisión de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Cada madrugada, [`puntuar_pagos.py`](./starter/ejercicio2/puntuar_pagos.py) calcula la probabilidad de fraude de los 300 pagos de ayer ([`pagos_ayer.csv`](./starter/ejercicio2/pagos_ayer.csv)) con el gradient boosting de la Semana 11, y arma la cola de revisión manual con los pagos que alcanzan el umbral de 0.10 que elegiste ese día. Mismo esqueleto del Ejercicio 1: los pasos 1 a 3 tienen `TODO`; el paso 4 (la cola) y el paso 5 (las pruebas de [`test_puntuar_pagos.py`](./starter/ejercicio2/test_puntuar_pagos.py)) solo tienen un comentario que dice qué hacer. Primero `python entrenar_fraude.py`; después resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`.

**Respuesta 1:** ¿cuántos pagos quedaron en la cola de revisión? ¿Cuántos fraudes esperarías encontrar en los 300 pagos, si la proporción es la de la Semana 11?

Quedaron 26 pagos en la cola de revisión, de 300. Con la proporción de la Semana 11 (alrededor de 5 % de fraudes), esperaría unos 15 fraudes en los 300 pagos.

**Respuesta 2:** este modelo corre por lotes, una vez al día. ¿Qué pierde la empresa por no evaluar cada pago en el momento en que ocurre? ¿Qué tendría que pasar con la revisión para que eso importe?

Pierde rapidez: un fraude cobrado a la una de la tarde no se revisa hasta la madrugada siguiente, y mientras tanto el dinero ya salió. Eso importa si la revisión pudiera bloquear el pago antes de cobrar, o si el fraude se repitiera con la misma tarjeta en horas; con una revisión que ya es manual y al día siguiente, el lote es suficiente.

**Respuesta 3:** la prueba de la cola de revisión arma su propia tabla de cuatro pagos con probabilidades escritas a mano, en vez de usar el modelo. ¿Qué gana la prueba con eso?

La prueba usa probabilidades escritas a mano para saber la respuesta correcta de antemano: puede comprobar la regla de la cola (qué pagos pasan el umbral) sin depender del modelo, de que se haya entrenado ni de sus cambios. Si usara el modelo, la prueba fallaría cada vez que el modelo cambia, aunque la regla estuviera bien.

**Si terminas antes:** sube `UMBRAL` a 0.50 y vuelve a correr `puntuar_pagos.py`. ¿Cuántos pagos quedan en la cola? ¿Siguen pasando todas las pruebas? ¿Por qué?

Con `UMBRAL = 0.50` la cola baja de 26 a 13 pagos. Las pruebas siguen pasando, porque `test_cola_de_revision` llama a `a_revisar(puntuados, 0.10)` con su propio umbral y sus propias probabilidades, así que no depende del valor de la constante `UMBRAL`.

## Ejercicio 3: el despliegue y las pruebas de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/despliegue.md`

Una página que diga si tu modelo se sirve por lotes o en línea, y por qué:

- Qué decisión habilita la predicción, quién la usa y cuánto tiempo puede esperar por ella (un número: milisegundos, horas, un día).
- Cuántos casos distintos hay que predecir, y si se conocen de antemano.
- Qué datos necesitan tus features en el momento de predecir, y si están disponibles en ese momento.
- Qué se pierde con el patrón que descartas.

### Entregable 2: las primeras pruebas de tu proyecto

Un archivo `psets/proyecto/modelado/test_pipeline_proyecto.py` con al menos tres pruebas sobre tu `pipeline_proyecto.py`, cada una con al menos un `assert`. Las pruebas arman sus propios datos (un `DataFrame` de pocas filas escrito a mano), no leen tu archivo de `data/`: en GitHub Actions ese archivo no existe. Ideas de qué probar: que la columna objetivo no está entre las que recibe el modelo; que una feature calculada da el valor que sabes calcular a mano; que una feature que mira hacia atrás en el tiempo no usa una fila del futuro; que la preparación acepta una categoría que no vio al entrenar.

Comprueba desde la raíz de tu fork que pasan, con el mismo comando que va a usar GitHub:

```
pytest psets/proyecto -v
```

### Entregable 3: la integración continua de tu fork

El archivo [`.github/workflows/pruebas.yml`](../../.github/workflows/pruebas.yml) le pide a GitHub que, en cada push, cree una máquina limpia, instale `requirements.txt` y corra `pytest psets/proyecto`. En tu fork viene apagado: en la página de tu fork, pestaña **Actions**, presiona "I understand my workflows, go ahead and enable them". Haz push de tus pruebas y espera la marca verde junto a tu commit.

**Pega el enlace a la ejecución de GitHub Actions donde pasan tus pruebas:**

El enlace a la ejecución se genera al hacer `git push` del fork: aparece en https://github.com/matt-rios-4/data-science-end-to-end/actions, en el workflow `pruebas.yml` (corre `pytest psets/proyecto -v`), en el commit con las pruebas del proyecto. En esta máquina esas mismas pruebas pasan: 28 passed.

**¿Qué patrón elegiste para tu proyecto, y qué número de latencia lo decide?**

Elegí el patrón por lotes: el monto estimado ayuda a decidir si leer una convocatoria, y esa decisión tolera una espera de unas 24 horas (las convocatorias tardan semanas en cerrar). El número que lo decide es esa latencia de 24 horas; con ella, el lote nocturno basta. Está detallado en `psets/proyecto/docs/despliegue.md`.

**Rompe a propósito una de tus pruebas (cambia un valor esperado), haz push y mira qué pasa en GitHub. Después arréglala. ¿Qué te dijo GitHub, y dónde lo viste?**

Si cambio un valor esperado en una prueba (por ejemplo, el monto esperado de 1 000 000 por 999), `pytest` falla y GitHub marca el commit con una X roja en la pestaña Actions y en el commit; el log del paso `pytest` muestra la línea del `assert` que falló, con el valor esperado y el obtenido. Al corregir el valor y volver a hacer push, el workflow vuelve a verde. (Lo comprobé localmente con `pytest`; la vista en GitHub es la de cualquier fallo del workflow.)

## Antes de la próxima sesión

**Lectura:** ["Journey to Full-Stack Data Scientist: Model Deployment"](https://towardsdatascience.com/journey-to-full-stack-data-scientist-model-deployment-f385f244ec67/), Towards Data Science.

Hoy la app lee las tarifas de una tabla calculada de noche. Pero cuando un pasajero escribe un destino que no estaba reservado, no hay ninguna fila que leer. ¿Qué tendría que existir para que la app le pregunte al modelo en ese momento, y qué le mandaría?

Tendría que existir un servicio siempre levantado (una API) que cargue el modelo y responda al instante, y la app le mandaría los datos del viaje como JSON: fecha y hora, zonas de origen y destino, distancia, pasajeros y método de pago. El servicio calcularía las demás features igual que en el entrenamiento y devolvería la tarifa.
