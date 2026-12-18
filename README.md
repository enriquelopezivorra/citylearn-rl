# ¿Mejora el conocimiento del futuro la gestión de la batería de un edificio?

Trabajo final de Introducción a la Inteligencia Artificial (UMH, curso 2026/27) — Enrique López Ivorra.
Memoria: [`memoria/memoria.pdf`](memoria/memoria.pdf).

Una vivienda con placa solar y batería decide cada hora cuánto cargar o descargar para pagar
lo menos posible con precios que cambian cada hora. Se estudia si conocer el precio y la
meteorología de las 24 h siguientes mejora esa gestión, y si depende del tipo de decisor:

- una **regla de autoconsumo** (guarda el sol que sobra y descarga cuando la luz está cara);
- un **optimizador lineal** que conoce el futuro exacto (y el **techo**: el máximo ahorro posible);
- tres agentes de aprendizaje por refuerzo **programados sin librerías de RL**:
  **Q-learning** tabular, **DQN** y **Double DQN**.

Todos los agentes tienen, además de N potencias fijas, una acción extra de **autoconsumo**.

## Resultado principal (bloques de test, 3 semillas)

| Decisor | Sin futuro | Con futuro (24 h) | Efecto del futuro |
| --- | --- | --- | --- |
| Optimizador lineal | 0,0 % | 34,5 % | +34,5 |
| Regla de autoconsumo | 28,7 % | — | — |
| Q-learning | 25,1 ± 0,6 % | 18,7 ± 0,4 % | −6,4 |
| DQN | 29,3 ± 0,1 % | **30,2 ± 0,1 %** | +0,8 |
| Double DQN | 28,7 ± 0,2 % | 29,3 ± 0,3 % | +0,6 |

Ahorro = 1 − factura / factura sin batería (media de los 4 bloques de test).
Techo: 34,6 %. Aleatoria: −59,7 %. Datos: `results/experimento/resumen.csv`.

## Entorno

- [CityLearn](https://github.com/citylearn-project/citylearn) 3.5.0, dataset
  `citylearn_challenge_2022_phase_all_plus_evs`, edificio `Building_2`: placa de 4 kW y batería
  de 6,4 kWh y 5 kW (eficiencia 78–90 %; carga más lenta por encima del 80 %). Solo se controla la batería.
- **Acción:** fracción de la potencia nominal en [−1, 1] (1 = cargar 5 kWh en esa hora).
- **Recompensa:** evaluación con el coste real, −(precio × energía comprada). Lo vertido a la red no
  se paga. Entrenamiento con el **ahorro** frente a no tener batería (mismo óptimo, menos ruido).
- **Episodio:** un bloque de 720 h. El año empieza el 1 de agosto y se divide en 12 bloques:
  8 de entrenamiento y 4 de test, uno por estación (`configs/base.yaml`).
- **Información sobre el futuro:** `sin_futuro` (13 variables de la hora actual) o `24h`
  (33 variables: + precio y tiempo exactos a 6, 12 y 24 h + 5 resúmenes de los precios de las 24 h).

## Instalación

Probado con Python 3.12–3.13. Todo se ejecuta en **CPU** (no hace falta GPU).

```bash
git clone https://github.com/enriquelopezivorra/citylearn-rl.git
cd citylearn-rl
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

La primera ejecución descarga el dataset automáticamente.

## Reproducir la memoria

Ejecutar en este orden, desde la carpeta del repositorio:

| Paso | Comando | Qué genera | Tiempo aprox. |
| --- | --- | --- | --- |
| 1. Referencias y techo | `python scripts/referencias.py configs/base.yaml` | `results/referencias.csv` | 3 min |
| 2. Selección de variables | `python scripts/analisis_variables.py configs/base.yaml` | `results/analisis_variables.csv` | 2 min |
| 3. Experimento completo | `python scripts/experimento.py configs/base.yaml configs/experimento.yaml --procesos 4` | `results/experimento/`, `models/experimento/` | 11 h (4 núcleos) |
| 4. Tabla y figuras 1–4 | `python scripts/figuras.py configs/base.yaml configs/experimento.yaml` | `results/experimento/tabla_final.*`, `figures/f1–f4` | 5 min |
| 5. Análisis del DQN | `python scripts/analisis_final.py configs/base.yaml` | `results/experimento/analisis_final.csv`, `figures/f5–f6` | 2 min |

El paso 3 se puede cortar y volver a lanzar: los entrenamientos terminados se guardan y se saltan.
Los resultados y modelos ya están en el repositorio, así que los pasos 4 y 5 funcionan sin repetir el 3.

### Experimento (`configs/experimento.yaml`)

1. **Fase 0.** Barrido del umbral de la regla de autoconsumo (0 a 0,25 $/kWh). Elegido: 0,12.
2. **Fase 1.** Barridos sin futuro, un hiperparámetro cada vez, 3 semillas:
   - Q-learning: N ∈ {3, 5, 7, 9, 11} y γ ∈ {0,9; 0,95; 0,97; 0,99; 0,995}
   - DQN y Double DQN: tasa ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2} y γ (mismos valores)

   Se elige, entre todas las configuraciones probadas, la de más ahorro en **entrenamiento**
   (evaluación voraz, ε = 0).
3. **Fase 2.** La configuración elegida se entrena también con futuro y ambas se evalúan en test.

Semillas fijadas (entorno, NumPy y PyTorch): 0, 1 y 2. Episodios fijados antes del experimento:
1 200 para el Q-learning y 400 para las redes.

## Estructura

```text
configs/       configuración de cada experimento (YAML)
src/           entorno, baselines, optimizador (techo), Q-learning, DQN, evaluación
scripts/       scripts de los pasos 1–5
results/       resultados en crudo (CSV); results/experimento/ = los de la memoria
models/        modelos entrenados (models/experimento/ = los de la memoria)
figures/       figuras de la memoria (f1–f6) y del análisis de variables
memoria/       memoria en PDF y en LaTeX
*/exploracion/ experimentos previos (versiones sin acción de autoconsumo, otros niveles de
               información, recompensa de coste...). No hacen falta para reproducir la memoria.
```

| Figura de la memoria | Fichero | Script |
| --- | --- | --- |
| Ahorro sin y con futuro | `figures/f3_futuro.png` | `figuras.py` |
| Barridos | `figures/f2_barridos.png` | `figuras.py` |
| Curvas de aprendizaje | `figures/f1_curvas.png` | `figuras.py` |
| Mapa de política del Q-learning | `figures/f4_politica.png` | `figuras.py` |
| Un día de ejemplo | `figures/f5_un_dia.png` | `analisis_final.py` |
| Cuándo se aparta el DQN de la regla | `figures/f6_dqn_frente_regla.png` | `analisis_final.py` |
