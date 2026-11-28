"""Techos teóricos con programación lineal (NO es aprendizaje por refuerzo).

- techo_perfecto: la mejor gestión posible de la batería conociendo TODO el futuro
  del bloque (precios, consumo y sol). Ningún agente puede superarlo.
- techo_horizonte: en cada hora se optimizan solo las próximas H horas (conocidas sin
  error), se aplica la decisión de esa hora y se repite (control de horizonte
  deslizante). Mide cuánto se puede ahorrar con H horas de información.

Modelo de la batería (simplificado respecto a CityLearn):
  soc_t = soc_{t-1} + eta * carga_t - descarga_t / eta,   0 <= soc_t <= capacidad
  0 <= carga_t, descarga_t <= potencia_nominal,   eta = sqrt(eficiencia)
  compra_t >= consumo_neto_t + carga_t - descarga_t,  compra_t >= 0
Objetivo: minimizar sum(precio_t * compra_t).
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


def cargar_datos(entorno):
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
    return {
        "neto": neto,
        "precios": precios,
        "capacidad": float(bat.capacity),
        "potencia": float(bat.nominal_power),
        "eta": float(np.sqrt(bat.efficiency)),
    }


def _optimizar(datos, t0, H, soc0):
    """Resuelve el problema lineal para las horas t0 .. t0+H-1. Devuelve (carga, descarga, coste)."""
    neto = np.take(datos["neto"], range(t0, t0 + H), mode="wrap")
    precio = np.take(datos["precios"], range(t0, t0 + H), mode="wrap")
    C, P, eta = datos["capacidad"], datos["potencia"], datos["eta"]
    # Variables: [carga (H), descarga (H), compra (H), soc (H)]
    n = 4 * H
    coste = np.zeros(n)
    coste[2 * H:3 * H] = precio
    A_ub, b_ub = lil_matrix((H, n)), np.empty(H)
    A_eq, b_eq = lil_matrix((H, n)), np.zeros(H)
    for t in range(H):
        # neto + carga - descarga - compra <= 0
        A_ub[t, t], A_ub[t, H + t], A_ub[t, 2 * H + t] = 1, -1, -1
        b_ub[t] = -neto[t]
        # soc_t - soc_{t-1} - eta*carga + descarga/eta = 0
        A_eq[t, 3 * H + t], A_eq[t, t], A_eq[t, H + t] = 1, -eta, 1 / eta
        if t > 0:
            A_eq[t, 3 * H + t - 1] = -1
        else:
            b_eq[t] = soc0
    limites = [(0, P)] * (2 * H) + [(0, None)] * H + [(0, C)] * H
    res = linprog(coste, A_ub=A_ub.tocsr(), b_ub=b_ub, A_eq=A_eq.tocsr(), b_eq=b_eq,
                  bounds=limites, method="highs")
    return res.x[:H], res.x[H:2 * H], res.fun


def coste_sin_bateria(datos, inicio, T):
    neto = datos["neto"][inicio:inicio + T]
    return float((datos["precios"][inicio:inicio + T] * np.clip(neto, 0, None)).sum())


def techo_perfecto(datos, inicio, T):
    """Coste mínimo del bloque conociendo todo su futuro."""
    _, _, coste = _optimizar(datos, inicio, T, soc0=0.0)
    return float(coste)


def techo_horizonte(datos, inicio, T, H):
    """Coste con control de horizonte deslizante de H horas (información perfecta a H h)."""
    soc, coste = 0.0, 0.0
    eta = datos["eta"]
    for t in range(inicio, inicio + T):
        carga, descarga, _ = _optimizar(datos, t, H, soc)
        c, d = carga[0], descarga[0]
        soc = soc + eta * c - d / eta
        coste += datos["precios"][t] * max(datos["neto"][t] + c - d, 0.0)
    return float(coste)
