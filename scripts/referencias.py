"""Paso 1: calcula todas las referencias en los bloques de test.

  - Baselines (políticas sencillas)
  - Techo perfecto (programación lineal conociendo todo el futuro del bloque)
  - Planificadores con horizonte H (1, 3, 6, 12, 24 h): cuánto vale conocer H horas
  El techo y los planificadores se ejecutan dentro de CityLearn: el optimizador decide
  y el simulador calcula el coste.

Uso (desde la carpeta del repositorio):
    python scripts/referencias.py configs/base.yaml
    python scripts/referencias.py configs/base.yaml --rapido     # sin planificadores

Guarda los resultados en results/referencias.csv y muestra un resumen.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines import BASELINES_24H, BASELINES_SIN_FUTURO  # noqa: E402
from src.entorno import cargar_config, crear_entorno  # noqa: E402
from src.evaluar import ejecutar_politica  # noqa: E402
from src.techo import PoliticaHorizonte, cargar_datos  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--rapido", action="store_true", help="no calcula los planificadores")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    T = cfg["horas_por_bloque"]
    filas = []

    for bloque in cfg["bloques_test"]:
        print(f"\n=== Bloque {bloque} ===")
        # --- Baselines: las reglas sencillas solo miran la hora y el precio actuales;
        #     la regla del percentil necesita el resumen de las próximas 24 h ---
        for info, politicas in (("sin_futuro", BASELINES_SIN_FUTURO), ("24h", BASELINES_24H)):
            entorno = crear_entorno(cfg, bloque, info=info)
            for nombre, politica in politicas.items():
                semillas = cfg["semillas"] if nombre == "aleatoria" else [cfg["semillas"][0]]
                for semilla in semillas:
                    rng = np.random.default_rng(semilla)
                    res = ejecutar_politica(
                        entorno, lambda s: politica(s, entorno.nombres, rng), seed=semilla)
                    res.pop("acciones")
                    filas.append({"bloque": bloque, "metodo": nombre, "info": info,
                                  "semilla": semilla, **res})
                print(f"  {nombre:<22} info {info:<10}  coste {res['coste']:7.2f} $")

        # --- Techo y planificadores: el optimizador decide y CityLearn calcula el coste ---
        entorno = crear_entorno(cfg, bloque, info="base")
        datos = cargar_datos(entorno, cfg["eficiencia_modelo_lp"])
        optimizadores = {"techo_perfecto": ("todo el bloque", PoliticaHorizonte(entorno, datos, None, T))}
        if not args.rapido:
            for H in cfg["horizontes_planificador"]:
                optimizadores[f"planificador_{H}h"] = (f"{H} h exactas",
                                                       PoliticaHorizonte(entorno, datos, H, T))
        for nombre, (info, politica) in optimizadores.items():
            res = ejecutar_politica(entorno, politica, seed=cfg["semillas"][0])
            res.pop("acciones")
            filas.append({"bloque": bloque, "metodo": nombre, "info": info,
                          "semilla": cfg["semillas"][0], **res})
            print(f"  {nombre:<22} info {info:<14}  coste {res['coste']:7.2f} $")

    df = pd.DataFrame(filas)
    # Ahorro de cada fila respecto a no usar la batería en su mismo bloque
    sin_bat = df[df.metodo == "sin_bateria"].groupby("bloque").coste.mean()
    df["coste_sin_bateria"] = df.bloque.map(sin_bat)
    df["ahorro"] = 1 - df.coste / df.coste_sin_bateria
    techo = df[df.metodo == "techo_perfecto"].set_index("bloque").ahorro
    df["pct_techo"] = df.ahorro / df.bloque.map(techo)

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/referencias.csv", index=False)

    resumen = (df.groupby(["metodo", "info"])[["ahorro", "pct_techo"]].mean()
               .sort_values("ahorro").reset_index())
    print("\n=== Resumen (media de los bloques de test) ===")
    for _, r in resumen.iterrows():
        print(f"  {r.metodo:<22} info {r['info']:<14}  ahorro {r.ahorro:7.1%}   % del techo {r.pct_techo:7.1%}")
    print("\nGuardado en results/referencias.csv")


if __name__ == "__main__":
    main()
