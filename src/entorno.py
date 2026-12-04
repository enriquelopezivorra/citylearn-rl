"""Creación del entorno CityLearn, recompensa por coste y niveles de información.

Uso típico:
    cfg = cargar_config("configs/base.yaml")
    env = crear_entorno(cfg, bloque=0)              # nivel de información del YAML
    estado, info = env.reset(seed=0)
    estado, recompensa, terminado, truncado, info = env.step(0.5)   # acción en [-1, 1]

Datos comprobados de CityLearn 3.5.0 con este dataset:
  - Un paso = 1 hora. Un bloque de 720 h da 719 decisiones (la última hora no se simula).
  - Acción = fracción de la POTENCIA nominal de la batería (5 kW):
    acción 1 = cargar 5 kWh esa hora; acción -1 = descargar 5 kWh.
  - Las columnas *_predicted_1, _2 y _3 NO son predicciones aproximadas: son los valores
    EXACTOS de dentro de 6, 12 y 24 horas (precio y tiempo).
"""
import os
import warnings

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")

from citylearn.citylearn import CityLearnEnv  # noqa: E402
from citylearn.reward_function import RewardFunction  # noqa: E402


def cargar_config(ruta):
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


class RecompensaCoste(RewardFunction):
    """Recompensa = -(precio x electricidad comprada a la red) en esta hora.

    Maximizar la recompensa equivale a minimizar la factura. La electricidad que
    se vierte a la red no se paga (consumo neto negativo -> coste 0), igual que en
    el KPI de coste de CityLearn. La recompensa que trae el dataset es para coches
    eléctricos y vale 0 sin coche.
    """

    def calculate(self, observations):
        costes = [
            o["electricity_pricing"] * max(o["net_electricity_consumption"], 0.0)
            for o in observations
        ]
        return [-sum(costes)] if self.central_agent else [-c for c in costes]


# Niveles de información sobre el futuro que puede ver el agente
NIVELES_INFO = {
    # Solo valores de la hora actual: se quitan las 15 columnas *_predicted_* -> 13 variables
    "sin_futuro": "sin previsiones",
    # Las 28 observaciones de CityLearn: valores actuales + valores exactos a 6, 12 y 24 h
    "base": "actual + 6, 12 y 24 h",
    # base + 5 resúmenes de los precios de las próximas 24 h (mercado diario) -> 33 variables
    "24h": "base + resumen de las 24 h",
}

NOMBRES_EXTRA = [
    "precio_relativo_24h",   # precio actual frente a la media de las próximas 24 h (z-score)
    "percentil_24h",         # fracción de las próximas 24 h que son más baratas que ahora
    "horas_a_mas_barata",    # horas hasta la hora más barata de las próximas 24 h (0-1)
    "horas_a_mas_cara",      # horas hasta la hora más cara de las próximas 24 h (0-1)
    "margen_24h",            # diferencia entre el precio máximo y el mínimo ($/kWh)
]


class EntornoBateria:
    """Envuelve CityLearn para trabajar con UN edificio y UNA acción (la batería).

    - reset() devuelve el estado como vector de NumPy.
    - step(accion) recibe un número en [-1, 1] y devuelve (estado, recompensa,
      terminado, truncado, info) con la recompensa como número.
    - `info` elige qué ve el agente del futuro (ver NIVELES_INFO).
    - `recompensa` elige la señal de aprendizaje:
        "coste"  -> r = -(lo que pago esta hora)                 (por defecto)
        "ahorro" -> r = -(lo que pago) + (lo que pagaría sin batería)
      Las dos llevan a la misma política óptima, porque lo que pagaría sin
      batería no depende de lo que haga el agente; pero "ahorro" quita el ruido
      del consumo de la casa y deja solo el efecto de la batería.
    """

    def __init__(self, env, info="24h", recompensa="coste"):
        if info not in NIVELES_INFO:
            raise ValueError(f"info debe ser uno de {list(NIVELES_INFO)}")
        if recompensa not in ("coste", "ahorro"):
            raise ValueError("recompensa debe ser 'coste' o 'ahorro'")
        self.recompensa = recompensa
        self.env = env
        self.info = info
        self.h = 24
        todos = list(env.observation_names[0])
        if info == "sin_futuro":
            self._columnas = [i for i, n in enumerate(todos) if "_predicted_" not in n]
        else:
            self._columnas = list(range(len(todos)))
        self.nombres = [todos[i] for i in self._columnas] + (NOMBRES_EXTRA if info == "24h" else [])
        edificio = env.buildings[0]
        raiz = env.schema["root_directory"]
        fichero = env.schema["buildings"][edificio.name]["pricing"]
        # Precios del año completo (no solo del bloque), para poder mirar 24 h hacia delante
        self.precios = pd.read_csv(os.path.join(raiz, fichero))["electricity_pricing"].to_numpy()
        # Coste de cada hora del año SIN batería: precio x lo que habría que comprar (load - solar)
        cfg_ed = env.schema["buildings"][edificio.name]
        sim = pd.read_csv(os.path.join(raiz, cfg_ed["energy_simulation"]))
        pv_kw = cfg_ed["pv"]["attributes"]["nominal_power"]
        neto = (sim["non_shiftable_load"] - sim["solar_generation"] * pv_kw / 1000).to_numpy()
        self.coste_sin_bateria = self.precios * np.maximum(neto, 0.0)
        self.inicio = env.episode_tracker.episode_start_time_step

    @property
    def n_estado(self):
        return len(self.nombres)

    def _extra(self):
        t = self.inicio + self.env.time_step
        fut = np.take(self.precios, range(t, t + self.h), mode="wrap")  # precios de t a t+23
        ahora = fut[0]
        return np.array([
            (ahora - fut.mean()) / (fut.std() + 1e-6),
            (fut < ahora).mean(),
            np.argmin(fut) / self.h,
            np.argmax(fut) / self.h,
            fut.max() - fut.min(),
        ], dtype=np.float32)

    def _estado(self, obs):
        base = np.asarray(obs[0], dtype=np.float32)[self._columnas]
        return np.concatenate([base, self._extra()]) if self.info == "24h" else base

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        self.inicio = self.env.episode_tracker.episode_start_time_step
        return self._estado(obs), info

    def step(self, accion):
        t = self.inicio + self.env.time_step           # hora del año que se va a simular
        obs, r, term, trunc, info = self.env.step([[float(accion)]])
        r = float(r[0])
        if self.recompensa == "ahorro":
            r += self.coste_sin_bateria[t]
        return self._estado(obs), r, term, trunc, info


def resolver_dataset(nombre):
    """Permite usar el nombre del dataset (se descarga solo) o una ruta a su schema.json."""
    ruta_local = os.environ.get("CITYLEARN_SCHEMA")
    return ruta_local if ruta_local else nombre


def crear_entorno(cfg, bloque, info=None, recompensa="coste"):
    """Crea el entorno para un bloque de 720 h (aprox. un mes) del año."""
    h = cfg["horas_por_bloque"]
    inicio = bloque * h
    env = CityLearnEnv(
        resolver_dataset(cfg["dataset"]),
        central_agent=True,
        buildings=[cfg["edificio"]],
        active_actions=["electrical_storage"],   # solo la batería (sin coches eléctricos)
        reward_function=RecompensaCoste,
        simulation_start_time_step=inicio,
        simulation_end_time_step=inicio + h - 1,
    )
    return EntornoBateria(env, info or cfg["info"], recompensa)
