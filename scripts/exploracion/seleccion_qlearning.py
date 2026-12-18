"""Elige la mejor configuración del Q-learning SIN mirar los bloques de test.

Cada tabla Q guardada en models/qlearning/ se ejecuta con ε = 0 en los 8 bloques de
ENTRENAMIENTO y se mide su ahorro. La configuración con más ahorro medio (5 semillas) es la
elegida. Así la elección no usa los meses de test, que quedan solo para el examen final.

Uso:
    python scripts/seleccion_qlearning.py configs/base.yaml

Guarda:
    results/qlearning_seleccion.csv   ahorro en entrenamiento por configuración, semilla y bloque
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.entorno import cargar_config, crear_entorno  # noqa: E402
from src.evaluar import ejecutar_politica  # noqa: E402
from src.qlearning import crear_acciones, discretizar  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    cfg = cargar_config(args.config)

    entornos = {b: crear_entorno(cfg, b) for b in cfg["bloques_entrenamiento"]}
    sin_bateria = {b: ejecutar_politica(e, lambda estado: 0.0)["coste"] for b, e in entornos.items()}

    filas = []
    archivos = sorted(glob.glob(os.path.join("models", "qlearning", "*.npy")))
    for i, archivo in enumerate(archivos, start=1):
        nombre, semilla = re.match(r"(.+)_s(\d+)\.npy", os.path.basename(archivo)).groups()
        Q = np.load(archivo)
        tabla = {3: "pequeña", 5: "mediana", 6: "grande"}[Q.ndim - 1]
        acciones = crear_acciones(Q.shape[-1])
        for bloque, entorno in entornos.items():
            coste = ejecutar_politica(
                entorno, lambda estado: acciones[int(np.argmax(Q[discretizar(estado, entorno.nombres, tabla)]))])["coste"]
            filas.append({"configuracion": nombre, "semilla": int(semilla), "bloque": bloque,
                          "coste": coste, "ahorro": 1 - coste / sin_bateria[bloque]})
        print(f"[{i}/{len(archivos)}] {nombre} semilla {semilla}", flush=True)

    d = pd.DataFrame(filas)
    d.to_csv(os.path.join("results", "qlearning_seleccion.csv"), index=False)
    resumen = 100 * d.groupby(["configuracion", "semilla"])["ahorro"].mean().groupby("configuracion").agg(["mean", "std"])
    resumen = resumen.sort_values("mean", ascending=False)
    print("\nAhorro en los bloques de ENTRENAMIENTO (media de 5 semillas):")
    for nombre, f in resumen.iterrows():
        print(f"  {nombre:24s} {f['mean']:5.1f} % ± {f['std']:.1f}")
    print(f"\nConfiguración elegida: {resumen.index[0]}")


if __name__ == "__main__":
    main()
