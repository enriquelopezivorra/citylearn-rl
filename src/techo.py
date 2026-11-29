"""Techo teórico y planificadores con programación lineal (NO es aprendizaje por refuerzo).

Un optimizador matemático planifica la batería conociendo el futuro y sus decisiones
se ejecutan DENTRO de CityLearn, así que el coste es el que da el simulador.

- PoliticaHorizonte(H=None) -> TECHO PERFECTO: cada hora planifica todo lo que queda del
  bloque conociendo su futuro sin error. Es un máximo: ninguna política puede superarlo.
- PoliticaHorizonte(H) -> PLANIFICADOR de horizonte deslizante: cada hora planifica solo
  las próximas H horas (conocidas sin error), aplica la decisión de esa hora y repite.
  Mide cuánto se ahorra conociendo H horas de futuro. NO es un techo para un agente que
  vea H horas: el planificador no da ningún valor a la energía guardada más allá de H,
  y un agente que aprende sí puede hacerlo (p. ej., con H = 1 el planificador ahorra 0 %
  y la regla por precio, que solo mira el precio actual, ahorra un 1,8 %).

Modelo de la batería usado por el optimizador (aproximación lineal de la de CityLearn):
  energia_t = energia_{t-1} + eta * carga_t - descarga_t / eta,  0 <= energia_t <= capacidad
  carga_t, descarga_t <= potencia_max(energia_{t-1})   (la batería carga más lento si está llena)
  compra_t >= consumo_neto_t + carga_t - descarga_t,  compra_t >= 0
  eta = sqrt(eficiencia_modelo)    (la eficiencia real de CityLearn varía con la potencia)
Objetivo: minimizar sum(precio_t * compra_t).

En CityLearn la acción es la fracción de la POTENCIA nominal: energía (kWh) = acción x 5 kW x 1 h.
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


def cargar_datos(entorno, eficiencia_modelo=0.83):
    """Lee del dataset las series del año completo y los parámetros de la batería."""
    env = entorno.env
    edificio = env.buildings[0]
    raiz = env.schema["root_directory"]
    cfg_ed = env.schema["buildings"][edificio.name]
    sim = pd.read_csv(os.path.join(raiz, cfg_ed["energy_simulation"]))
    precios = pd.read_csv(os.path.join(raiz, cfg_ed["pricing"]))["electricity_pricing"].to_numpy()
    pv_kw = cfg_ed["pv"]["attributes"]["nominal_power"]
    # solar_generation del CSV está en W por kW de placas
    neto = (sim["non_shiftable_load"] - sim["solar_generation"] * pv_kw / 1000).to_numpy()
    bat = edificio.electrical_storage
    curva_x, curva_y = bat.capacity_power_curve  # potencia máxima (fracción) según la carga (fracción)
    return {
        "neto": neto,
        "precios": precios,
        "capacidad": float(bat.capacity),
        "potencia": float(bat.nominal_power),
        "eta": float(np.sqrt(eficiencia_modelo)),
        "curva": list(zip(curva_x, curva_y)),
    }


def _optimizar(datos, t0, H, energia0):
    """Planifica las horas t0 .. t0+H-1 partiendo de `energia0` kWh en la batería.
    Devuelve (carga, descarga) en kWh por hora, del lado de la red."""
    neto = np.take(datos["neto"], range(t0, t0 + H), mode="wrap")
    precio = np.take(datos["precios"], range(t0, t0 + H), mode="wrap")
    C, P, eta = datos["capacidad"], datos["potencia"], datos["eta"]
    curva = datos["curva"]
    # Rectas de la curva potencia-carga: potencia_max = P * (a + b * energia / C)
    rectas = []
    for (x0, y0), (x1, y1) in zip(curva[:-1], curva[1:]):
        b = (y1 - y0) / (x1 - x0)
        rectas.append((y0 - b * x0, b))

    # Variables: [carga (H), descarga (H), compra (H), energia (H)]
    n = 4 * H
    coste = np.zeros(n)
    coste[2 * H:3 * H] = precio
    filas = H * (1 + 2 * len(rectas))
    A_ub, b_ub = lil_matrix((filas, n)), []
    k = 0
    for t in range(H):
        # neto + carga - descarga - compra <= 0
        A_ub[k, t], A_ub[k, H + t], A_ub[k, 2 * H + t] = 1, -1, -1
        b_ub.append(-neto[t])
        k += 1
        # carga y descarga limitadas por la curva: x_t - P*b/C * energia_{t-1} <= P*a
        for a, b in rectas:
            for col in (t, H + t):
                A_ub[k, col] = 1
                if t > 0:
                    A_ub[k, 3 * H + t - 1] = -P * b / C
                    b_ub.append(P * a)
                else:
                    b_ub.append(P * (a + b * energia0 / C))
                k += 1
    A_eq, b_eq = lil_matrix((H, n)), np.zeros(H)
    for t in range(H):
        # energia_t - energia_{t-1} - eta*carga + descarga/eta = 0
        A_eq[t, 3 * H + t], A_eq[t, t], A_eq[t, H + t] = 1, -eta, 1 / eta
        if t > 0:
            A_eq[t, 3 * H + t - 1] = -1
        else:
            b_eq[t] = energia0
    limites = [(0, P)] * (2 * H) + [(0, None)] * H + [(0, C)] * H
    res = linprog(coste, A_ub=A_ub[:k].tocsr(), b_ub=b_ub, A_eq=A_eq.tocsr(), b_eq=b_eq,
                  bounds=limites, method="highs")
    return res.x[:H], res.x[H:2 * H]


class PoliticaHorizonte:
    """Control de horizonte deslizante: cada hora planifica las próximas H horas
    con la carga REAL de la batería que da el simulador y aplica solo la primera decisión.

    H = None -> techo perfecto: cada hora planifica todo lo que queda del bloque
    (conoce todo el futuro del bloque)."""

    def __init__(self, entorno, datos, H=None, T=720):
        self.entorno, self.datos, self.H, self.T = entorno, datos, H, T
        self.i_soc = entorno.nombres.index("electrical_storage_soc")

    def __call__(self, estado):
        paso = self.entorno.env.time_step
        t = self.entorno.inicio + paso
        H = self.T - paso if self.H is None else self.H
        energia = float(estado[self.i_soc]) * self.datos["capacidad"]
        carga, descarga = _optimizar(self.datos, t, H, energia)
        return (carga[0] - descarga[0]) / self.datos["potencia"]
