# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Hay que saber quién es la audiencia, qué sabe del tema, qué decisión tiene que tomar y cuánto tiempo tiene. Recomienda evitar o traducir la jerga técnica a términos que la audiencia entienda, y explicar cada concepto con ejemplos de su mundo.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Les da un lugar explícito: hay que decir qué no se sabe y qué tan seguros son los resultados, porque ocultarlos hace perder credibilidad y puede llevar a decisiones equivocadas. La incertidumbre se presenta con claridad, sin esconderla en notas al pie.

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Al científico de datos: "El MAE del modelo de tarifa pasó de 1.18 a 4.29 desde el 16 de noviembre; hay deriva conceptual."

Al gerente: "Desde mediados de noviembre las tarifas estimadas se equivocan casi cuatro veces más, y estamos perdiendo dinero por cada viaje mal cobrado."

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

A la gerente le diría cuántos dólares se equivocan en promedio las tarifas (por ejemplo, "hoy el error típico es de unos 4 dólares por viaje, antes era de 1") o el porcentaje de viajes con un error mayor a cierto monto; el MAE en dólares y en lenguaje de negocio, no la sigla.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

Cambian la métrica (error absoluto medio frente a dólares perdidos o viajes mal cobrados), el título (descriptivo frente a la conclusión), la cantidad de series (varias frente a la mínima necesaria), los colores (neutros con un solo color de énfasis), las etiquetas de los ejes (con unidades de negocio), la anotación de la causa y de la acción, y el nivel de detalle: el técnico muestra el desempeño de todo el periodo, el ejecutivo solo el cambio que importa.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**Título:** El error del modelo de tarifa se cuadruplicó desde la semana del 16 de noviembre.

- Gráfico: MAE semanal por tipo de tarifa (taxímetro y tarifa fija), con el MAE de prueba como línea de referencia.
- El error de los viajes con taxímetro sube de unos 1.2 a unos 4.3 dólares; el de tarifa fija casi no cambia.
- Interpretación: deriva conceptual (cambió la tarifa cobrada, no los viajes).
- Qué no hace el modelo: no sabe del aumento de tarifas hasta que se reentrena.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**Título:** Desde mediados de noviembre, muchos pasajeros pagan más de lo que les mostró la app.

- Gráfico: porcentaje de pasajeros que pagaron más de 20 % sobre lo estimado, por semana, con las dos últimas semanas resaltadas.
- La estimación dejó de reflejar la tarifa real de la ciudad.
- Recomendamos reentrenar el modelo con los viajes de noviembre.
- Qué no hace el modelo: no ajusta solo las tarifas cuando la ciudad las cambia.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

Mi voto fue por la opción que dice que una misma conclusión se comunica distinto según la audiencia: el equipo técnico necesita la métrica, la validación y las limitaciones; quien decide, el efecto en el negocio y su costo, sin jerga.

**Tu razonamiento:**

La diapositiva técnica muestra el MAE por semana y la comparación con la referencia; la ejecutiva dice cuántos pasajeros pagan más de lo mostrado y qué se recomienda. Mezclar las dos hace que ninguna audiencia entienda lo que debe decidir.

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

No cambié de voto. La discusión en pareja reforzó que el título de la diapositiva debe ser la conclusión ("desde mediados de noviembre, muchos pasajeros pagan más...") y no el nombre de la métrica.

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

El paso 4 dio una oración descriptiva sobre el costo del fraude, con la cifra pero sin decir qué hacer con ella. Le falta la recomendación y qué se necesita para decidir: qué umbral usar, cuánto cuesta la alternativa y qué riesgo queda.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

Entre septiembre y noviembre el modelo de fraude dejó de detectar una parte importante de los fraudes, y cada fraude no detectado cuesta unos 40 dólares. Recomendamos bajar el umbral de alerta a 0.10, que reduce la pérdida aunque aumenta las revisiones manuales. Necesitamos aprobación para reforzar el equipo de revisión. El riesgo que queda es que el costo real por fraude sea distinto del supuesto.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

Lo diría en las dos versiones, pero con distinto detalle: en el mensaje ejecutivo, en una frase clara ("asumimos 40 dólares por fraude, como en la Semana 11"), y en el técnico con su origen. Si el costo real fuera la mitad, el umbral óptimo subiría y habría menos conveniencia en revisar tanto; la recomendación se mantendría en dirección, pero con menos alertas.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

En la versión ejecutiva usé el monto estimado total en dólares y la pérdida evitada, que se calculan a partir de los awards con monto conocido; en la técnica aparece solo el MAE en log10. Salen de multiplicar el error por el número de awards y por el valor típico del funder.

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

La limitación de que el modelo solo se entrenó con awards que tienen monto en USD (una parte pequeña del total). En la versión técnica la dije con el porcentaje de awards cubiertos y el posible sesgo; en la ejecutiva, como una frase simple: "el modelo solo cubre los awards con monto publicado".

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Apagaría el modelo si el error semanal supera de forma sostenida el doble del error de prueba durante varias semanas, o si falla la validación de los datos de entrada. El dueño del proyecto tendría que enterarse de inmediato, y también quien use las estimaciones para decidir.
