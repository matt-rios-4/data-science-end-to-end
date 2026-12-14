# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

La deriva de datos es un cambio en la distribución de las entradas del modelo (por ejemplo, de repente llegan muchos más viajes al aeropuerto en un feriado). La deriva conceptual es un cambio en la relación entre las entradas y lo que se predice (por ejemplo, la ciudad aumenta la tarifa del taxímetro: los viajes son los mismos pero cuestan más).

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Porque miden cosas distintas y se complementan. El desempeño solo se conoce cuando llega la verdad, con demora; la deriva de datos se ve de inmediato y avisa temprano. Pero la deriva de datos no siempre empeora el modelo, y la conceptual no se ve en las entradas, solo en el desempeño.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió la relación entre el viaje y su tarifa (deriva conceptual): por ejemplo un aumento de tarifas. Mirando solo los viajes que llegan no lo hubiera detectado, porque sus distribuciones son iguales a las de octubre; solo se ve comparando con la tarifa real.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Para una semana en la que nada cambió espero un PSI cercano a 0, pero no exactamente 0, porque 300 viajes no reproducen la referencia por puro azar. El máximo en 200 semanas fue pequeño, muy por debajo de los umbrales habituales (0.1 a 0.25), lo que da una idea del ruido normal.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

En la semana de feriado espero que el PSI suba mucho (cambia la distribución de entradas) y que el MAE cambie poco, porque el modelo ya vio viajes al aeropuerto. En la semana del aumento espero lo contrario: PSI casi igual al normal (los viajes son los mismos) y MAE mucho más alto.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

No necesariamente: el PSI alto dice que las entradas cambiaron, no que el modelo se equivoque más. Si el modelo ya conoce esos viajes (el aeropuerto tiene tarifa casi fija), su error casi no sube. Es deriva de datos sin pérdida de desempeño.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Elegiría un umbral algo mayor que el máximo de las semanas normales (por ejemplo 0.15), para que casi no haya falsas alarmas, y que aun así detecte la mayoría de las semanas de feriado. Lo justifico con dos números de la tabla: la fracción de falsas alarmas en semanas normales (cercana a 0) y la detección en feriados (alta).

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 |
| Feriado, aeropuerto ×4 | 0.1887 | 0.1964 | 0.9694 |
| Aumento de 20% | 0.0767 | 0.0615 | 4.1638 |

La deriva de datos (feriado) sube el PSI por encima del máximo de las semanas normales y casi no cambia el MAE; la deriva conceptual (aumento de tarifas) casi no mueve el PSI pero cuadruplica el error: solo se ve cuando llega la tarifa real.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

Mi voto fue por la opción que dice que el PSI mide cuánto cambió la distribución de los datos que llegan respecto a la de entrenamiento, y que una deriva de datos puede ocurrir sin que el error del modelo suba (o al revés, con deriva conceptual).

**Tu razonamiento:**

El PSI compara proporciones por categoría o por intervalo: es 0 si son iguales y crece al separarse. Detecta cambios en lo que llega (deriva de datos), pero no en lo que se paga por los mismos datos (deriva conceptual); el umbral hay que elegirlo con una simulación de semanas normales para limitar las falsas alarmas.

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

No cambié de voto. Al discutir en pareja confirmamos la distinción entre deriva de datos y conceptual, y que el umbral sale de la simulación y no de una regla fija.

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

Después de cada semana normal, `/deriva` mostró PSI bajos y alerta en falso; en la semana de feriado el PSI de la distancia o de la zona superó el umbral y la alerta se encendió una vez llena la ventana. No me sorprendió ninguna: la alerta de deriva solo reacciona a cambios en las entradas.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La alerta del MAE de la sesión pasada (comparar predicciones contra tarifas cobradas) sí la habría visto. Tarda más porque necesita la verdad: hay que esperar a que se cobren los viajes y se unan con sus predicciones.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Si la alerta de deriva está encendida y el MAE sube: deriva de datos con efecto; revisar el modelo y reentrenar con datos nuevos. Si la deriva está encendida y el MAE no cambia: deriva de datos sin efecto; solo observar. Si la deriva está apagada pero el MAE sube: deriva conceptual; revisar qué cambió en la relación (tarifas, precios) y reentrenar. Si ninguna se enciende: nada.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Una semana donde cambie otra variable que el monitor no mira, por ejemplo el método de pago o la hora del día. Podría empeorar el modelo si esa variable influye en la tarifa; el monitor no lo vería porque solo mira distancia y zona de origen.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

La deriva de datos más probable en GrantMatch es que cambie la mezcla de funders o de duraciones (nuevos programas), y empeoraría el modelo si llegan funders que el entrenamiento no vio. La deriva conceptual sería que cambien los montos típicos por inflación o por cambios de política de financiamiento: los mismos awards costarían más.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

No hago nada urgente: reviso qué feature cambió y si el modelo ya conoce esa zona de la distribución. Si el desempeño se mantiene sigo observando y dejo la alerta como aviso. Si en las semanas siguientes el desempeño empieza a bajar, reentreno con los datos nuevos.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Al científico de datos: "El PSI de la distancia subió a 0.3 en la semana del 16, pero el MAE se mantiene, así que es deriva de datos sin impacto." A quien paga: "El servicio sigue estimando bien las tarifas, aunque esta semana hubo más viajes al aeropuerto; no hace falta intervenir."
