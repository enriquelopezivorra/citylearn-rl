"""Entrena y evalúa el Q-learning con varias semillas, y guarda los resultados.

Uso:
    python scripts/entrenar_qlearning.py configs/base.yaml configs/qlearning.yaml
    python scripts/entrenar_qlearning.py configs/base.yaml configs/qlearning.yaml --procesos 4
    python scripts/entrenar_qlearning.py configs/base.yaml configs/qlearning.yaml --cambiar tabla=pequeña
    python scripts/entrenar_qlearning.py configs/base.yaml configs/qlearning.yaml --cambiar n_acciones=5 --semillas 0 1

--cambiar  cambia un hiperparámetro del YAML sin tocar el archivo (sirve para los barridos)
--procesos cuántos entrenamientos a la vez (uno por núcleo del procesador)

Guarda (el nombre lleva la tabla y lo que se haya cambiado, p. ej. "mediana_n_acciones=5"):
    results/qlearning/<nombre>.csv         una fila por semilla y bloque de test: coste, ahorro, % del techo
    results/qlearning/<nombre>_curvas.csv  ahorro de cada episodio de entrenamiento (curva de aprendizaje)
    models/qlearning/<nombre>_s<semilla>.npy   la tabla Q aprendida
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.entorno import cargar_config  # noqa: E402
from src.qlearning import entrenar, evaluar  # noqa: E402


def una_semilla(argumentos):
    """Entrena y evalúa con una semilla. Devuelve (filas de test, curva de aprendizaje)."""
    cfg, hp, semilla, nombre = argumentos
    t0 = time.time()
    Q, acciones, ahorros = entrenar(cfg, hp, semilla)
    filas = evaluar(cfg, Q, acciones, hp["tabla"])
    np.save(os.path.join("models", "qlearning", f"{nombre}_s{semilla}.npy"), Q)
    for fila in filas:
        fila["semilla"] = semilla
        fila["segundos_entrenamiento"] = time.time() - t0
    curva = pd.DataFrame({"semilla": semilla, "episodio": np.arange(1, len(ahorros) + 1), "ahorro": ahorros})
    print(f"semilla {semilla} terminada en {time.time() - t0:.0f} s", flush=True)
    return filas, curva


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("config_qlearning")
    parser.add_argument("--semillas", type=int, nargs="+", default=None)
    parser.add_argument("--cambiar", nargs="+", default=[], metavar="CLAVE=VALOR")
    parser.add_argument("--procesos", type=int, default=1)
    args = parser.parse_args()

    cfg = cargar_config(args.config)
    hp = cargar_config(args.config_qlearning)
    for cambio in args.cambiar:
        clave, valor = cambio.split("=", 1)
        if clave not in hp:
            raise ValueError(f"'{clave}' no está en {args.config_qlearning}")
        hp[clave] = yaml.safe_load(valor)     # "5" -> 5, "0.95" -> 0.95, "mediana" -> "mediana"
    semillas = args.semillas if args.semillas is not None else cfg["semillas"]
    nombre = "_".join([hp["tabla"]] + [c for c in args.cambiar if not c.startswith("tabla=")])

    os.makedirs(os.path.join("results", "qlearning"), exist_ok=True)
    os.makedirs(os.path.join("models", "qlearning"), exist_ok=True)
    print(f"Q-learning '{nombre}': {hp['episodios']} episodios, semillas {semillas}, {args.procesos} proceso(s)")

    trabajos = [(cfg, hp, s, nombre) for s in semillas]
    if args.procesos > 1:
        with Pool(args.procesos) as pool:
            salidas = pool.map(una_semilla, trabajos)
    else:
        salidas = [una_semilla(t) for t in trabajos]

    # Ahorro y % del techo de cada bloque, con las referencias de scripts/referencias.py
    ref = pd.read_csv(os.path.join("results", "referencias.csv"))
    sin_bateria = ref[ref["metodo"] == "sin_bateria"].set_index("bloque")["coste"]
    techo = ref[ref["metodo"] == "techo_perfecto"].set_index("bloque")["coste"]

    tabla = pd.DataFrame([f for filas, _ in salidas for f in filas])
    tabla["metodo"] = "qlearning"
    tabla["configuracion"] = nombre
    tabla["coste_sin_bateria"] = tabla["bloque"].map(sin_bateria)
    tabla["ahorro"] = 1 - tabla["coste"] / tabla["coste_sin_bateria"]
    tabla["pct_techo"] = (tabla["coste_sin_bateria"] - tabla["coste"]) / (tabla["coste_sin_bateria"] - tabla["bloque"].map(techo))
    for clave, valor in hp.items():
        tabla[f"hp_{clave}"] = valor
    tabla.to_csv(os.path.join("results", "qlearning", f"{nombre}.csv"), index=False)
    pd.concat([c for _, c in salidas]).to_csv(os.path.join("results", "qlearning", f"{nombre}_curvas.csv"), index=False)

    # Resumen: ahorro medio de los 4 bloques para cada semilla, y luego media y desviación entre semillas
    por_semilla = tabla.groupby("semilla")[["ahorro", "pct_techo"]].mean()
    print("\nAhorro en los bloques de test (media de los 4 bloques):")
    for s, f in por_semilla.iterrows():
        print(f"  semilla {s}: ahorro {100 * f['ahorro']:5.1f} %   ({100 * f['pct_techo']:5.1f} % del techo)")
    print(f"  MEDIA:     ahorro {100 * por_semilla['ahorro'].mean():5.1f} % ± {100 * por_semilla['ahorro'].std(ddof=0):.1f}"
          f"   ({100 * por_semilla['pct_techo'].mean():5.1f} % del techo)")
    print(f"\nGuardado en results/qlearning/{nombre}.csv, {nombre}_curvas.csv y models/qlearning/")


if __name__ == "__main__":
    main()
