"""Ejecuta una política durante un episodio completo y mide sus resultados.

Sirve igual para los baselines y, más adelante, para los agentes entrenados
(evaluación voraz: epsilon = 0).
"""
import time

import numpy as np

KPIS_CITYLEARN = {
    "cost_total": "coste_rel",                    # coste / coste sin batería
    "carbon_emissions_total": "co2_rel",          # CO2 / CO2 sin batería
    "ramping_average": "ramping_rel",             # cambios bruscos de consumo
    "daily_peak_average": "pico_diario_rel",      # pico de consumo diario
}


def ejecutar_politica(entorno, politica, seed=0):
    """Ejecuta `politica(estado)` en `entorno` hasta el final del episodio.

    Devuelve un diccionario con:
      coste    -> $ pagados por la electricidad comprada (= -retorno)
      retorno  -> suma de recompensas
      acciones -> lista de acciones tomadas (para figuras)
      y los KPI de CityLearn relativos a no usar la batería (1.0 = igual).
    """
    estado, _ = entorno.reset(seed=seed)
    terminado = False
    retorno = 0.0
    acciones = []
    t0 = time.time()
    while not terminado:
        accion = float(np.clip(politica(estado), -1.0, 1.0))
        estado, recompensa, term, trunc, _ = entorno.step(accion)
        retorno += recompensa
        acciones.append(accion)
        terminado = term or trunc

    kpis = entorno.env.evaluate()
    kpis = kpis[kpis["level"] == "district"].set_index("cost_function")["value"]
    resultado = {
        "coste": -retorno,
        "retorno": retorno,
        "segundos": time.time() - t0,
        "acciones": acciones,
    }
    for nombre_cl, nombre in KPIS_CITYLEARN.items():
        resultado[nombre] = float(kpis.get(nombre_cl, np.nan))
    return resultado
