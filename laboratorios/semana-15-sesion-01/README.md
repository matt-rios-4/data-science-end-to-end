# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

El artículo divide la vida del modelo en desarrollo, validación, despliegue, monitoreo y retiro. Dice que hay que retirarlo cuando queda obsoleto, deja de cumplir su objetivo o una norma, o cuesta más de lo que aporta, y que al retirarlo hay que documentar la decisión, avisar a quien lo usa, tener un reemplazo, archivar el modelo y sus datos, y cerrar los accesos.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No alcanza: un lunes cualquiera nadie sabe si el modelo está "obsoleto". Hace falta un criterio operativo escrito antes: qué métrica, qué umbral, cuántos períodos seguidos y qué respuesta (revisar, ajustar o retirar), además de quién decide. Sin eso la decisión depende de la intuición del momento.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

Apagaría el modelo si su error pasa a ser peor que el de la línea base (MAE en log10 mayor que 0.40) durante dos años seguidos con al menos 20 montos publicados, o si un grupo de awards queda sistemáticamente subestimado (sesgo mayor que +0.60 en log10). El responsable del proyecto decide, y se avisa a quienes usan las estimaciones (`psets/proyecto/docs/criterio_retirada.md`).

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Esperaría a la siguiente semana antes de apagar: una sola semana mala puede ser un accidente, y apagar de inmediato deja a los pasajeros sin estimación y sin un reemplazo. Pero esperar una semana más significa que casi la mitad de los pasajeros paga más de lo que le mostró la app, así que habría que ajustar (reentrenar) desde ya y apagar solo si la segunda semana sigue mal.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No creo que valga igual para todas las zonas: el 4.4 % es un promedio que puede esconder zonas donde el modelo se equivocaba más. Espero que esté peor una zona con pocos viajes de entrenamiento o con tarifas más variables, por ejemplo Harlem, porque el modelo vio menos casos y se equivoca más; un promedio bajo no garantiza que nadie salga perjudicado.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

El día que el script dice `retirar`, hay que apagar el modelo, avisar a quien decide y a operaciones, activar el reemplazo y documentar la decisión. El pasajero deja de ver la tarifa estimada que calculaba el modelo y pasa a ver el reemplazo (una tarifa por distancia con una fórmula fija o la tarifa del taxímetro), con menos precisión pero sin sorpresas.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

Mi voto fue por la opción que dice que el criterio de retirada debe escribirse antes, con métrica, umbral y número de períodos medibles con el monitoreo, y no como un "si el modelo empeora" genérico.

**Tu razonamiento:**

Un criterio medible (por ejemplo, más del 20 % de pasajeros pagando más de 20 % sobre lo estimado en dos semanas seguidas) evita decidir con el miedo del momento, distingue ajustar de retirar y define quién actúa. Una frase genérica no se puede comprobar con los datos que ya se registran.

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

No cambié de voto. Mi pareja y yo coincidimos en que esperar una semana evita apagar por un accidente, y que hay que fijar de antemano cuántas semanas malas justifican retirar.

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

Dio `ajustar` la semana del 16 y la del 23 la marcó `esperar`. El script no la juzga todavía porque la semana no es madura: faltan contracargos por confirmarse (hasta 21 días), por lo que su recall calculado todavía está inflado o incompleto y no es definitivo.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Salió la tarjeta extranjera. En la unidad de quien paga: de cada 100 compras legítimas con tarjeta extranjera, unas 10 se mandan a revisión; en el total, unas 3 o 4 de cada 100. Quien paga con tarjeta extranjera recibe casi el triple de revisiones.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

Aunque el modelo funcionara bien en total, ese grupo recibe muchas más falsas alarmas. No retiraría el modelo: ajustaría, con un umbral distinto o una revisión del grupo. Debería decidirlo el responsable del producto junto con riesgo y con fraude, y necesitan saber cuántos clientes afecta, cuánto cuesta la molestia y si los clientes pueden reclamar.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Con `HOY` en 2026-12-21 la semana del 23 de noviembre ya es madura: sus fraudes ya se confirmaron y la decisión pasa de `esperar` a ajustar o retirar según su recall y costo. Una semana de espera cambió la decisión porque llegaron los contracargos que faltaban y el recall deja de ser provisional.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

Si se hubieran aplicado a mis datos de monitoreo, se habría cumplido la condición de revisar por deriva de datos cuando llegaran funders o duraciones distintas a las de entrenamiento, y la condición de ajustar si el error de las semanas con montos reales supera el doble del de prueba.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

El error perjudica más a los awards grandes (centros y programas de varios años), que el modelo subestima: tienen pocos ejemplos y una cola larga, así que cualquier error en log10 equivale a millones de dólares. Perjudica también a los funders con pocos awards en el entrenamiento, porque casi no hay datos con que aprender sus montos típicos.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
