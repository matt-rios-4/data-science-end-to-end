# Semana 13, Sesión 1: Despliegue en producción: versionado y registro de modelos

> Objetivo de la sesión: versionar y registrar el modelo desplegado de tu proyecto, explicando qué problema resuelve un registro de modelos frente a sobrescribir el mismo archivo cada vez que se reentrena.

**Lectura previa de esta sesión:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 10: Infrastructure and Tooling for MLOps.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El registro de modelos es parte del mismo servidor de MLflow que usas desde la Semana 11: se levanta solo al iniciar el Codespace, en el puerto 5050 (si no responde, `bash .devcontainer/mlflow-server.sh`). Los scripts lo encuentran por la variable `MLFLOW_TRACKING_URI`. Los laboratorios de hoy son scripts.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la gobernanza de modelos, y qué componentes la forman?**

Es el conjunto de reglas y controles con que una organización decide cómo se construye, valida, despliega, usa y retira cada modelo, para que se pueda confiar en él y auditarlo. Lo forman la documentación del desarrollo (objetivo, datos, supuestos), un inventario central de modelos, la validación independiente, el despliegue con monitoreo continuo, y roles claros de quién desarrolla, valida, aprueba y retira.

**El artículo pide un inventario central de modelos. ¿Qué datos tendría que tener ese inventario sobre cada modelo, y para qué los necesita alguien que no lo entrenó?**

Para cada modelo: nombre y propósito, responsable, versión y estado (desarrollo, producción o retirado), con qué datos se entrenó, métricas de validación, dónde está desplegado y desde cuándo. Quien no lo entrenó lo necesita para saber si puede confiar en sus salidas, reproducirlo, explicar una predicción y decidir si hay que reentrenarlo o retirarlo, sin reconstruirlo desde el código.

## Pregunta de apertura

La sesión pasada, tu servicio cargaba `modelo.joblib`. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

No lo sabría: al sobrescribir el archivo, la predicción de hoy no queda atada a ningún modelo concreto y el modelo anterior ya no existe. Para volver atrás tendría que reentrenar con los mismos datos y código y esperar que salga igual. Hace falta guardar cada modelo con una versión que no se reutilice, que cada predicción diga qué versión la calculó, y que "cuál está en producción" sea un puntero que se pueda mover.

## Ejercicio 1: la tarifa, con registro

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa de la sesión pasada, ahora con el modelo en el registro de MLflow en vez de un archivo. [`registrar_modelo.py`](./starter/ejercicio1/registrar_modelo.py) entrena la red neuronal con el número de neuronas que le pases y la registra como una versión nueva del modelo `tarifa-taxis`. [`promover.py`](./starter/ejercicio1/promover.py) pone el alias `produccion` en la versión que le pases. [`versiones.py`](./starter/ejercicio1/versiones.py) lista las versiones con su error y sus alias (no lo modifiques). [`servicio.py`](./starter/ejercicio1/servicio.py) carga la versión que tiene el alias `produccion`. Los 4 `TODO`: registrar, promover, cargar desde el registro y responder qué versión calculó cada tarifa.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python registrar_modelo.py 64
python versiones.py
python promover.py 1
pytest -v
```

**Respuesta 1 (antes de los TODO):** `registrar_modelo.py` dice `Version None`, `versiones.py` no imprime nada y `promover.py` termina con un error. ¿Qué dice el error, y qué te dice sobre lo que hay en el registro?

El error dice que el alias `produccion` no existe (`RestException: alias not found`). Sin el TODO 1 nada se registra, por eso la versión sale `None` y `versiones.py` no lista nada: el registro está vacío y no hay a qué versión ponerle el alias, aunque el TODO 2 estuviera resuelto.

**Respuesta 2 (TODO 1):** registra dos versiones, una con 64 neuronas y otra con 8. Antes de correr `versiones.py`, ¿cuántas versiones esperas ver, y qué pasó con la primera cuando registraste la segunda?

Espero ver dos versiones, la 1 (64 neuronas) y la 2 (8 neuronas). A la primera no le pasa nada: sigue en el registro con su corrida y su métrica, porque el registro asigna el número siguiente en vez de reemplazar. Es la diferencia con sobrescribir `modelo.joblib`.

**Respuesta 3 (TODO 2 y 3):** pon `produccion` en la versión 2 y levanta el servicio (`uvicorn servicio:app --port 8000`). ¿Qué versión dice `/salud`? Ahora mueve el alias a la versión 1 sin reiniciar uvicorn: ¿qué versión responde el servicio? ¿Y después de reiniciarlo?

Con el alias en la versión 2, `/salud` dice versión 2. Si muevo el alias a la 1 sin reiniciar uvicorn, el servicio sigue respondiendo con la 2, porque el modelo se carga una sola vez al arrancar. Después de reiniciar, responde la versión 1. Hacer rollback es mover el alias y reiniciar (o volver a desplegar).

**Respuesta 4 (TODO 4):** las pruebas usan un modelo de prueba y una versión inventada, `"7"`, sin servidor de MLflow. ¿Qué prueba falla antes del `TODO 4`, y qué comprueba que el `/salud` no comprobaba?

Falla `test_cada_prediccion_dice_que_version_la_calculo`: antes del TODO 4 la respuesta de `/predecir` no incluye `version_modelo`. Esa prueba comprueba que cada tarifa lleve la versión que la calculó; `/salud` solo dice qué versión está cargada ahora, y no sirve para responder un reclamo sobre una tarifa de ayer.

**Lo que respondió el servicio:**

La versión 1 (red de 64 neuronas) tuvo MAE 1.1695 y la versión 2 (8 neuronas) 1.1877. Con el alias en la versión 2, `/salud` dijo `version_modelo: "2"` y la tarifa del viaje de Midtown al aeropuerto (26.4 km, 2 pasajeros, tarjeta) fue 69.98 con `"version_modelo": "2"`; con la versión 1 la tarifa es parecida (cerca de 70). Con el alias ya movido pero sin reiniciar, el servicio sigue diciendo `"2"`.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

Mi voto fue por la opción que dice que registrar el modelo con un nombre y una versión (y un alias para producción) permite saber qué modelo produjo cada predicción y volver al anterior con solo mover el alias.

**Tu razonamiento:**

Un archivo suelto reemplazado no deja rastro de qué se usó ni cómo volver atrás. El registro guarda cada versión con su corrida y su métrica; el alias cambia cuál sirve sin borrar nada, y cada predicción lleva `version_modelo`.

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

No cambié de voto. Al discutir en pareja coincidimos en que el rollback es mover el alias y reiniciar el servicio, porque el modelo se carga una sola vez al arrancar.

## Ejercicio 2: el ciclo de vida del modelo de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El equipo de fraude entrena modelos candidatos cada tanto, y quiere una regla: una versión llega a `produccion` solo si detecta más fraudes (mayor recall al umbral de 0.10) que la que está ahí. [`ciclo_fraude.py`](./starter/ejercicio2/ciclo_fraude.py) entrena tres candidatos, registra cada uno y decide si lo promueve. Los pasos 1 a 3 tienen `TODO`: registrar una versión con sus métricas, leer la métrica de una versión y averiguar qué versión está en producción. Los pasos 4 (decidir y mover el alias) y 5 (etiquetar la versión con el resultado) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python ciclo_fraude.py`.

**Respuesta 1:** ¿qué versión quedó en producción, y por qué no la última que se registró?

Quedó en producción la versión que tiene el mayor recall al umbral de 0.10 entre las promovidas, no la última registrada. La primera entra porque no había ninguna en producción, y cada candidato posterior la reemplaza solo si su recall es estrictamente mayor. Llegar último no da prioridad.

**Respuesta 2:** la regresión logística muy regularizada tiene la mayor precisión de las tres. ¿Por qué la regla la rechazó? ¿Qué tendría que cambiar en la regla si la empresa decide que las falsas alarmas cuestan más que los fraudes no detectados?

Porque la regla compara únicamente el recall, y esa regresión muy regularizada casi no da alertas: acierta en las pocas que da (precisión alta) pero deja pasar casi todos los fraudes. Si las falsas alarmas cuestan más que los fraudes no detectados, habría que comparar un costo esperado (c_FP·FP + c_FN·FN) o la precisión con un recall mínimo, y revisar también el umbral.

**Respuesta 3:** abre el modelo `fraude-pagos` en la interfaz de MLflow (puerto 5050, pestaña **Models**). Si dentro de un mes alguien pregunta por qué la versión 3 nunca llegó a producción, ¿dónde está la respuesta?

En el registro de modelos, en esa versión: sus etiquetas dicen `validacion = rechazada` y `comparada_con = <versión de producción>`, y desde la versión se llega a la corrida con sus métricas. Así la decisión queda documentada sin preguntarle a nadie.

**Si terminas antes:** vuelve a correr `python ciclo_fraude.py`. ¿Cuántas versiones hay ahora, y cuál está en producción? ¿Es lo que esperabas?

Hay más versiones que antes (se crearon tres nuevas) y sigue en producción la misma. Es lo esperado: los candidatos se reentrenan con los mismos datos y semillas, salen idénticos, y la regla exige un recall estrictamente mayor, así que no reemplazan a la actual. El costo es que el registro acumula versiones duplicadas.

## Ejercicio 3: el registro de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio que construiste la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: el modelo, en el registro

- `servicio/registrar_modelo.py`: entrena tu modelo final, guarda su métrica principal en la corrida y lo registra como una versión nueva de un modelo con el nombre de tu proyecto. Cada vez que lo corres crea una versión; ninguna reemplaza a otra.
- `servicio/promover.py`: pone el alias `produccion` en la versión que le pases.
- Al menos dos versiones registradas (por ejemplo, con dos valores de un hiperparámetro), y una de ellas con el alias `produccion`.

Corre los scripts desde `psets/proyecto/` como módulos (`python -m servicio.registrar_modelo`), para que encuentren `modelado/`.

### Entregable 2: el servicio sabe qué versión sirve

- El script que exportaba el modelo (Semana 12) ahora exporta la versión con el alias `produccion`, y guarda su número junto al modelo (por ejemplo, en `servicio/modelo_version.txt`). La imagen lleva los dos archivos adentro: el contenedor no necesita llegar al servidor de MLflow.
- `/salud` y cada predicción responden `version_modelo`.
- Una prueba en `servicio/test_api.py` que compruebe que la predicción incluye la versión, con un modelo de prueba y una versión inventada.

### Entregable 3: `docs/despliegue.md`

Agrega la sección **Versionado y registro**: cómo se llama tu modelo en el registro, qué versión está en producción y con qué métrica, con qué criterio se mueve el alias, y los pasos para volver a la versión anterior.

**¿Con qué criterio decides que una versión nueva de tu modelo pasa a producción? ¿Quién lo decide en tu proyecto, y dónde queda registrada la decisión?**

Una versión nueva pasa a producción si baja el MAE en log10 sobre el mismo corte por fecha (prueba desde 2020) y no empeora la subestimación de los awards grandes. Lo decide el equipo del proyecto, y la decisión queda en MLflow (el alias y las etiquetas de cada versión) y en `docs/despliegue.md`.

**Si tu servicio corre en un contenedor sin acceso al servidor de MLflow, ¿cómo sabe qué versión está sirviendo?**

Porque la versión viaja con el modelo: el script de exportación baja la versión con el alias `produccion`, guarda el modelo y escribe su número en `modelo_version.txt`. El Dockerfile copia ambos archivos, el servicio lee el número al arrancar y lo devuelve en `/salud` y en cada predicción, sin consultar nunca MLflow.

## Antes de la próxima sesión

**Lectura:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Se degrada en silencio: la latencia y `/salud` solo dicen que el servicio responde, no que las respuestas sigan siendo buenas. Si cambian los datos de entrada (data drift) o la relación entre variables y monto (concept drift), el error sube sin que nadie lo note. Me enteraría monitoreando la calidad: comparar las estimaciones con los valores reales cuando lleguen, por versión, y vigilar la distribución de las entradas y las predicciones.
