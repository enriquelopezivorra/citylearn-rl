"""Paso 1: calcula todas las referencias en los bloques de test.

  - Baselines (políticas sencillas) con el estado de 3 h y con el de 24 h
  - Techo perfecto (programación lineal conociendo todo el futuro)
  - Techos con horizonte H (3, 6, 12, 24 h)

Uso (desde la carpeta del repositorio):
    python scripts/referencias.py configs/base.yaml
    python scripts/referencias.py configs/base.yaml --rapido     # sin techos por horizonte

Guarda los resultados en results/referencias.csv y muestra un resumen.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines import BASELINES_3H, BASELINES_24H  # noqa: E402
from src.entorno import cargar_config, crear_entorno  # noqa: E402
from src.evaluar import ejecutar_politica  # noqa: E402
from src.techo import (cargar_datos, coste_sin_bateria, techo_horizonte,  # noqa: E402
                       techo_perfecto)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--rapido", action="store_true", help="no calcula los techos por horizonte")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    T = cfg["horas_por_bloque"]
    filas = []

    for bloque in cfg["bloques_test"]:
        print(f"\n=== Bloque {bloque} ===")
        # --- Baselines: los que no usan el futuro se ejecutan con 3 h; la regla
        #     del percentil necesita la información de 24 h ---
        solo_24h = {k: v for k, v in BASELINES_24H.items() if k not in BASELINES_3H}
        for horizonte, politicas in ((3, BASELINES_3H), (24, solo_24h)):
            entorno = crear_entorno(cfg, bloque, horizonte_precios=horizonte)
            for nombre, politica in politicas.items():
                semillas = cfg["semillas"] if nombre == "aleatoria" else [cfg["semillas"][0]]
                for semilla in semillas:
                    rng = np.random.default_rng(semilla)
                    res = ejecutar_politica(
                        entorno, lambda s: politica(s, entorno.nombres, rng), seed=semilla)
                    res.pop("acciones")
                    filas.append({"bloque": bloque, "metodo": nombre, "info_h": horizonte,
                                  "semilla": semilla, **res})
                print(f"  {nombre:<22} info {horizonte:>2} h  coste {res['coste']:7.2f} $")

        # --- Techos (programación lineal) ---
        datos = cargar_datos(entorno)
        inicio = bloque * T
        base = coste_sin_bateria(datos, inicio, T)
        filas.append({"bloque": bloque, "metodo": "techo_perfecto", "info_h": np.inf,
                      "coste": techo_perfecto(datos, inicio, T), "coste_lp_sin_bateria": base})
        print(f"  {'techo_perfecto':<22}            coste {filas[-1]['coste']:7.2f} $")
        if not args.rapido:
            for H in cfg["horizontes_techo"]:
                coste = techo_horizonte(datos, inicio, T, H)
                filas.append({"bloque": bloque, "metodo": f"techo_{H}h", "info_h": H,
                              "coste": coste, "coste_lp_sin_bateria": base})
                print(f"  {'techo_' + str(H) + 'h':<22}            coste {coste:7.2f} $")

    df = pd.DataFrame(filas)
    # Ahorro de cada fila respecto a no usar la batería en su mismo bloque
    sin_bat = df[df.metodo == "sin_bateria"].groupby("bloque").coste.mean()
    df["coste_sin_bateria"] = df.bloque.map(sin_bat)
    df["ahorro"] = 1 - df.coste / df.coste_sin_bateria
    techo = df[df.metodo == "techo_perfecto"].set_index("bloque").ahorro
    df["pct_techo"] = df.ahorro / df.bloque.map(techo)

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/referencias.csv", index=False)

    resumen = (df.groupby(["metodo", "info_h"])[["ahorro", "pct_techo"]].mean()
               .sort_values("ahorro").reset_index())
    print("\n=== Resumen (media de los bloques de test) ===")
    for _, r in resumen.iterrows():
        info = "—" if r.info_h == np.inf else f"{r.info_h:g} h"
        print(f"  {r.metodo:<22} info {info:>5}  ahorro {r.ahorro:7.1%}   % del techo {r.pct_techo:7.1%}")
    print("\nGuardado en results/referencias.csv")


if __name__ == "__main__":
    main()
