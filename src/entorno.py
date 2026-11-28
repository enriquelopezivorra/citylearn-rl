"""Creación del entorno CityLearn, recompensa por coste y wrapper de precios futuros.

Uso típico:
    cfg = cargar_config("configs/base.yaml")
    env = crear_entorno(cfg, bloque=0)
    estado, info = env.reset(seed=0)
    estado, recompensa, terminado, truncado, info = env.step(0.5)   # acción en [-1, 1]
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
    se vierte a la red no se paga (consumo neto negativo -> coste 0).
    La recompensa que trae el dataset es para coches eléctricos y vale 0 sin coche.
    """

    def calculate(self, observations):
        costes = [
            o["electricity_pricing"] * max(o["net_electricity_consumption"], 0.0)
            for o in observations
        ]
        return [-sum(costes)] if self.central_agent else [-c for c in costes]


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
    - Si horizonte_precios > 3, añade al estado 5 resúmenes de los precios de las
      próximas `horizonte_precios` horas (mercado diario: precios publicados con un
      día de antelación).
    """

    def __init__(self, env, horizonte_precios=24):
        self.env = env
        self.h = horizonte_precios
        self.con_futuro = horizonte_precios > 3
        self.nombres = list(env.observation_names[0]) + (NOMBRES_EXTRA if self.con_futuro else [])
        edificio = env.buildings[0]
        raiz = env.schema["root_directory"]
        fichero = env.schema["buildings"][edificio.name]["pricing"]
        # Precios del año completo (no solo del bloque), para poder mirar 24 h hacia delante
        self.precios = pd.read_csv(os.path.join(raiz, fichero))["electricity_pricing"].to_numpy()
        self.inicio = env.episode_tracker.episode_start_time_step

    @property
    def n_estado(self):
        return len(self.nombres)

    def _extra(self):
        t = self.inicio + self.env.time_step
        fut = np.take(self.precios, range(t, t + self.h), mode="wrap")
        ahora = fut[0]
        return np.array([
            (ahora - fut.mean()) / (fut.std() + 1e-6),
            (fut < ahora).mean(),
            np.argmin(fut) / self.h,
            np.argmax(fut) / self.h,
            fut.max() - fut.min(),
        ], dtype=np.float32)

    def _estado(self, obs):
        base = np.asarray(obs[0], dtype=np.float32)
        return np.concatenate([base, self._extra()]) if self.con_futuro else base

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        self.inicio = self.env.episode_tracker.episode_start_time_step
        return self._estado(obs), info

    def step(self, accion):
        obs, r, term, trunc, info = self.env.step([[float(accion)]])
        return self._estado(obs), float(r[0]), term, trunc, info


def resolver_dataset(nombre):
    """Permite usar el nombre del dataset (se descarga solo) o una ruta a su schema.json."""
    ruta_local = os.environ.get("CITYLEARN_SCHEMA")
    return ruta_local if ruta_local else nombre


def crear_entorno(cfg, bloque, horizonte_precios=None):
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
    if horizonte_precios is None:
        horizonte_precios = cfg["horizonte_precios"]
    return EntornoBateria(env, horizonte_precios)
