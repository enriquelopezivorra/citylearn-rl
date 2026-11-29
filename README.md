# Gestión energética de un edificio con aprendizaje por refuerzo (CityLearn)

Trabajo final de Introducción a la Inteligencia Artificial (UMH, curso 2026/27) — Enrique López Ivorra.

Un agente aprende a decidir cada hora cuándo cargar y cuándo descargar la batería de un
edificio con placas solares para minimizar la factura eléctrica con precios dinámicos.
Se compara con reglas fijas, con planificadores que conocen el futuro durante H horas y con
el techo teórico (programación lineal con información perfecta).

## Entorno

- [CityLearn](https://github.com/citylearn-project/citylearn) 3.5.0, dataset
  `citylearn_challenge_2022_phase_all_plus_evs`, edificio `Building_2`: placas de 4 kW y
  batería de 6,4 kWh y 5 kW (eficiencia 78–90 % según la potencia; carga más lenta por
  encima del 79 %). Solo se controla la batería.
- **Acción:** fracción de la potencia nominal, en [−1, 1]. Acción 1 = cargar 5 kWh en esa
  hora; acción −1 = descargar 5 kWh.
- **Recompensa:** −(precio × electricidad comprada a la red). Lo vertido a la red no se paga,
  igual que en el KPI de coste de CityLearn.
- **Episodio:** un bloque de 30 días (720 h, 719 decisiones: la última hora no se simula).
  El año empieza el 1 de agosto y se divide en 12 bloques: 8 de entrenamiento y 4 de test,
  uno por estación (`configs/base.yaml`).
- **Información sobre el futuro** (parámetro `info`):

  | Nivel | Qué ve el agente | Variables |
  | --- | --- | --- |
  | `sin_futuro` | Solo valores de la hora actual | 13 |
  | `base` | Las observaciones de CityLearn: valores actuales y valores **exactos** de dentro de 6, 12 y 24 h (precio y tiempo) | 28 |
  | `24h` | `base` + 5 resúmenes de los precios de las próximas 24 h (mercado diario) | 33 |

  Nota: en este dataset las columnas `*_predicted_1/2/3` no son predicciones aproximadas,
  sino los valores reales de dentro de 6, 12 y 24 horas.

## Instalación

Probado con Python 3.12–3.13. Todo se ejecuta en **CPU** (no hace falta GPU).

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

La primera ejecución descarga el dataset automáticamente.

## Reproducir los resultados

| Paso | Comando | Resultado | Tiempo aprox. |
| --- | --- | --- | --- |
| 1. Referencias | `python scripts/referencias.py configs/base.yaml` | `results/referencias.csv` | 3 min |

(Se irán añadiendo los pasos de entrenamiento, barridos y figuras.)

## Estructura

```text
configs/   configuración de cada experimento (YAML)
src/       entorno, baselines, techo y planificadores, evaluación
scripts/   scripts que se ejecutan desde la terminal
results/   resultados en crudo (CSV)
models/    modelos entrenados
figures/   figuras de la memoria
```

## Resultados de referencia (media de los 4 bloques de test)

| Método | Información | Ahorro frente a no usar la batería | % del techo |
| --- | --- | --- | --- |
| Aleatorio | sin futuro | −59,7 % | — |
| Regla por percentil de precio | resumen 24 h | −2,2 % | — |
| Regla por horario | sin futuro | 0,8 % | 2,2 % |
| Regla por precio | sin futuro | 1,8 % | 4,1 % |
| Planificador 1 h | 1 h exacta | 0,0 % | 0,0 % |
| Planificador 3 h | 3 h exactas | 9,7 % | 28,6 % |
| Planificador 6 h | 6 h exactas | 26,5 % | 76,8 % |
| Planificador 12 h | 12 h exactas | 34,3 % | 98,9 % |
| Planificador 24 h | 24 h exactas | 34,5 % | 99,9 % |
| **Techo perfecto** | todo el bloque | **34,6 %** | 100 % |

**Techo perfecto:** un optimizador (programación lineal) conoce todo el futuro del bloque y
decide cada hora; sus decisiones se ejecutan en CityLearn, así que el coste es el del
simulador. Ninguna política puede superarlo. El optimizador usa un modelo lineal de la
batería (eficiencia 0,83 y carga más lenta cerca del 100 %) calibrado solo con bloques de
entrenamiento (el plan y el simulador difieren un 0,3 %).

**Planificadores:** igual que el techo, pero solo ven las próximas H horas. Miden cuánto vale
la información, pero **no son un techo** para un agente que vea H horas: no dan valor a la
energía guardada más allá de H. Por ejemplo, el planificador de 1 h ahorra un 0 % y la regla
por precio, que solo mira el precio actual, un 1,8 %.

Ni el techo ni los planificadores son aprendizaje por refuerzo: son la vara de medir.
