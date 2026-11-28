# Gestión energética de un edificio con aprendizaje por refuerzo (CityLearn)

Trabajo final de Introducción a la Inteligencia Artificial (UMH, curso 2026/27) — Enrique López Ivorra.

Un agente aprende a decidir cada hora cuándo cargar y cuándo descargar la batería de un
edificio con placas solares para minimizar la factura eléctrica con precios dinámicos.
Se compara con reglas fijas y con el techo teórico (programación lineal con información
perfecta del futuro).

## Entorno

- [CityLearn](https://github.com/citylearn-project/citylearn) 3.5.0, dataset
  `citylearn_challenge_2022_phase_all_plus_evs`, edificio `Building_2`, solo la batería
  (6,4 kWh, 5 kW, eficiencia 90 %) y placas de 4 kW.
- Episodio: un bloque de 30 días (720 pasos de 1 h). El año se divide en 12 bloques;
  entrenamiento con 8 y evaluación con 4 (uno por estación), definidos en `configs/base.yaml`.
- Recompensa: −(precio × electricidad comprada a la red).
- Dos versiones del estado: 28 observaciones de CityLearn (precio con predicción a 3 h) o
  33, añadiendo 5 resúmenes de los precios de las próximas 24 h (mercado diario).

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
| 1. Referencias y techos | `python scripts/referencias.py configs/base.yaml` | `results/referencias.csv` | 1–2 min |

(Se irán añadiendo los pasos de entrenamiento, barridos y figuras.)

## Estructura

```text
configs/   configuración de cada experimento (YAML)
src/       entorno, baselines, techos teóricos y evaluación
scripts/   scripts que se ejecutan desde la terminal
results/   resultados en crudo (CSV)
models/    modelos entrenados
figures/   figuras de la memoria
```

## Resultados de referencia (bloques de test)

| Método | Información | Ahorro frente a no usar la batería | % del techo |
| --- | --- | --- | --- |
| Aleatorio | 3 h | −59,7 % | — |
| Regla por percentil de precio | 24 h | −2,2 % | — |
| Regla por horario | 3 h | 0,8 % | 2,3 % |
| Regla por precio | 3 h | 1,8 % | 4,3 % |
| Techo con horizonte de 3 h | 3 h | 8,4 % | 24,3 % |
| Techo con horizonte de 6 h | 6 h | 21,0 % | 61,9 % |
| Techo con horizonte de 12 h | 12 h | 33,2 % | 97,2 % |
| Techo con horizonte de 24 h | 24 h | 33,9 % | 99,7 % |
| Techo perfecto | todo el bloque | 34,0 % | 100 % |

Los techos usan un modelo lineal de la batería y conocen el futuro sin error dentro de su
horizonte; no son aprendizaje por refuerzo, solo la vara de medir.
