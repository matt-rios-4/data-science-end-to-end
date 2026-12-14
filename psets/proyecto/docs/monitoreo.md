# Monitoreo del modelo de monto

Todo se corre desde `psets/proyecto/`, con `servicio/modelo.joblib` exportado.

```
python -m monitoreo.simular_deriva      # simula deriva, elige el umbral y deja la referencia
python -m monitoreo.simular_lote        # estima 600 awards de prueba como si llegaran uno a uno
python -m monitoreo.desempeno           # une las estimaciones con el monto real publicado
```

## Deriva de datos y deriva conceptual

- **Deriva de datos:** cambia lo que llega. Para GrantMatch, que de repente lleguen muchos más awards de un funder (por ejemplo, NIH) o de otra escala de apoyo.
- **Deriva conceptual:** cambia lo que se paga por los mismos awards (inflación, cambios de política de un funder). Los awards llegan igual; lo que cambia es el monto real.

El servicio guarda los últimos 100 awards que recibe y calcula en `/deriva` el PSI de dos features categóricas, `funder_name` y `escala_apoyo`, contra la mezcla de los awards de prueba (desde 2020), que es lo que recibe un servicio que arranca hoy. Contra la mezcla de entrenamiento, hasta las ventanas normales dan un PSI de `funder_name` de unos 0.38 (la mezcla de funders menores cambió), y la alerta estaría siempre encendida.

## La simulación (`simular_deriva.py`)

200 ventanas de 100 awards por escenario, con semillas 0 a 199, sobre los awards de prueba:

| Escenario | PSI `funder_name` (promedio) | PSI `escala_apoyo` | MAE log10 | Sesgo | Alertas con umbral 0.20 |
|---|---|---|---|---|---|
| Normal (nada cambió) | 0.032 | 0.020 | 0.297 | +0.108 | 1 % |
| Datos: 8 veces más awards de NIH | 1.042 | 0.072 | 0.285 | +0.036 | 100 % |
| Conceptual: monto real +40 % | 0.032 | 0.020 | 0.354 | +0.254 | 1 % |

- La deriva de datos sube el PSI más de 30 veces y casi no cambia el MAE: el modelo ya conocía a NIH, así que la alerta avisa de un cambio que, en este caso, no empeora el modelo.
- La deriva conceptual no mueve el PSI (los awards son los mismos) pero sube el error y el sesgo. Solo se ve cuando llega el monto real: el monitor de deriva no puede detectarla.
- **Umbral elegido: 0.20.** En 200 ventanas normales el PSI de `funder_name` tuvo un promedio de 0.03 y un máximo de 0.26; con 0.20 solo el 1 % de las ventanas normales alerta (falsas alarmas) y las ventanas con deriva de datos alertan el 100 % de las veces. Un umbral de 0.10 daría más falsas alarmas; uno de 0.30 dejaría pasar derivas moderadas.
- La alerta está en el servicio: `GET /deriva` devuelve `"alerta": true` cuando la ventana está llena y algún PSI pasa 0.20. El umbral y la ventana salen de `monitoreo/referencia_deriva.json`, que deja la simulación y copia la imagen de Docker.

## El desempeño con demora (`desempeno.py`)

El servicio guarda cada estimación con su `award_key`. El monto real de un award llega meses después, cuando el funder lo publica, así que el desempeño se calcula por año con la cobertura de montos ya publicados. La simulación de lote, con demoras de publicación inventadas entre 30 y 730 días:

| Año | Estimaciones | Con monto | MAE log10 | Sesgo |
|---|---|---|---|---|
| 2020 | 170 | 170 | 0.304 | +0.03 |
| 2021 | 147 | 147 | 0.285 | +0.05 |
| 2022 | 109 | 109 | 0.323 | +0.18 |
| 2023 | 90 | 90 | 0.299 | +0.15 |
| 2024 | 64 | 64 | 0.249 | +0.07 |
| 2025 | 20 | 14 | 0.270 | +0.17 |

Contra la referencia de prueba (0.2947), ninguno pasa el máximo de alerta (1.25 veces la referencia). El sesgo siempre es positivo: el modelo subestima, que es el error caro de GrantMatch (descartar una convocatoria grande creyendo que es chica).

## Lo que no ve el monitoreo actual

- La subestimación de los awards grandes (1 M USD o más) queda diluida en el promedio: en prueba, su sesgo es de +0.49 en log10 (casi un factor 3), contra −0.03 del resto.
- Una deriva en otra feature que no está en la lista (`funding_type`, `lead_institution_type`).
- Un funder nuevo: se codifica como ceros y el servicio estima solo con las demás features; `funder_conocido` queda en el registro para contarlo.
