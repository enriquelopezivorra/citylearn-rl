"""Entrena y evalúa el DQN (o el Double DQN) con varias semillas, y guarda los resultados.

Uso:
    python scripts/entrenar_dqn.py configs/base.yaml configs/dqn.yaml --procesos 4
    python scripts/entrenar_dqn.py configs/base.yaml configs/dqn.yaml --procesos 4 --cambiar doble=true
    python scripts/entrenar_dqn.py configs/base.yaml configs/dqn.yaml --procesos 4 --cambiar tasa_aprendizaje=0.0003
    python scripts/entrenar_dqn.py configs/base.yaml configs/dqn.yaml --procesos 5 --cambiar accion_autoconsumo=true tasa_aprendizaje=0.0003

--cambiar  cambia un hiperparámetro del YAML sin tocar el archivo (sirve para los barridos)
--procesos cuántos entrenamientos a la vez (uno por núcleo del procesador)

Guarda (el nombre es "dqn" o "double_dqn" más lo que se haya cambiado, p. ej. "dqn_tasa_aprendizaje=0.0003"):
    results/dqn/<nombre>.csv          una fila por semilla y bloque de test: coste, ahorro, % del techo
    results/dqn/<nombre>_seleccion.csv lo mismo en los bloques de ENTRENAMIENTO (para elegir sin mirar el test)
    results/dqn/<nombre>_curvas.csv   ahorro de cada episodio de entrenamiento (curva de aprendizaje)
    models/dqn/<nombre>_s<semilla>.pt la red aprendida y su escalador
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.entorno import cargar_config  # noqa: E402
from src.dqn import entrenar, evaluar  # noqa: E402


def una_semilla(argumentos):
    """Entrena y evalúa con una semilla. Devuelve (filas de test, filas de entrenamiento, curva)."""
    cfg, hp, semilla, nombre = argumentos
    torch.set_num_threads(1)                  # cada proceso usa un núcleo
    t0 = time.time()
    red, acciones, escalador, ahorros = entrenar(cfg, hp, semilla)
    test = evaluar(cfg, red, acciones, escalador, hp)
    seleccion = evaluar(cfg, red, acciones, escalador, hp, bloques=cfg["bloques_entrenamiento"])
    torch.save({"red": red.state_dict(), "media": escalador.media, "desviacion": escalador.desviacion,
                "acciones": acciones, "hp": hp}, os.path.join("models", "dqn", f"{nombre}_s{semilla}.pt"))
    for fila in test + seleccion:
        fila["semilla"] = semilla
        fila["segundos_entrenamiento"] = time.time() - t0
    curva = pd.DataFrame({"semilla": semilla, "episodio": np.arange(1, len(ahorros) + 1), "ahorro": ahorros})
    print(f"semilla {semilla} terminada en {time.time() - t0:.0f} s", flush=True)
    return test, seleccion, curva


def tabla_resultados(filas, cfg, nombre, hp, sin_bateria, techo=None):
    tabla = pd.DataFrame(filas)
    tabla["metodo"] = ("double_dqn" if hp["doble"] else "dqn") + ("_hibrido" if hp["accion_autoconsumo"] else "")
    tabla["configuracion"] = nombre
    tabla["coste_sin_bateria"] = tabla["bloque"].map(sin_bateria)
    tabla["ahorro"] = 1 - tabla["coste"] / tabla["coste_sin_bateria"]
    if techo is not None:
        tabla["pct_techo"] = (tabla["coste_sin_bateria"] - tabla["coste"]) / (tabla["coste_sin_bateria"] - tabla["bloque"].map(techo))
    for clave, valor in hp.items():
        tabla[f"hp_{clave}"] = valor
    return tabla


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("config_dqn")
    parser.add_argument("--semillas", type=int, nargs="+", default=None)
    parser.add_argument("--cambiar", nargs="+", default=[], metavar="CLAVE=VALOR")
    parser.add_argument("--procesos", type=int, default=1)
    args = parser.parse_args()

    cfg = cargar_config(args.config)
    hp = cargar_config(args.config_dqn)
    for cambio in args.cambiar:
        clave, valor = cambio.split("=", 1)
        if clave not in hp:
            raise ValueError(f"'{clave}' no está en {args.config_dqn}")
        hp[clave] = yaml.safe_load(valor)
    semillas = args.semillas if args.semillas is not None else cfg["semillas"]
    base = ("double_dqn" if hp["doble"] else "dqn") + ("_hibrido" if hp["accion_autoconsumo"] else "")
    nombre = "_".join([base] + [c for c in args.cambiar if not c.startswith(("doble=", "accion_autoconsumo="))])

    os.makedirs(os.path.join("results", "dqn"), exist_ok=True)
    os.makedirs(os.path.join("models", "dqn"), exist_ok=True)
    print(f"'{nombre}': {hp['episodios']} episodios, semillas {semillas}, {args.procesos} proceso(s)")

    trabajos = [(cfg, hp, s, nombre) for s in semillas]
    if args.procesos > 1:
        with Pool(args.procesos) as pool:
            salidas = pool.map(una_semilla, trabajos)
    else:
        salidas = [una_semilla(t) for t in trabajos]

    # Coste sin batería en cada bloque (test: de las referencias; entrenamiento: se calcula aquí)
    ref = pd.read_csv(os.path.join("results", "referencias.csv"))
    sin_bateria = ref[ref["metodo"] == "sin_bateria"].set_index("bloque")["coste"].to_dict()
    techo = ref[ref["metodo"] == "techo_perfecto"].set_index("bloque")["coste"]
    from src.entorno import crear_entorno
    from src.evaluar import ejecutar_politica
    for b in cfg["bloques_entrenamiento"]:
        sin_bateria[b] = ejecutar_politica(crear_entorno(cfg, b), lambda estado: 0.0)["coste"]

    test = tabla_resultados([f for t, _, _ in salidas for f in t], cfg, nombre, hp, sin_bateria, techo)
    sel = tabla_resultados([f for _, s, _ in salidas for f in s], cfg, nombre, hp, sin_bateria)
    test.to_csv(os.path.join("results", "dqn", f"{nombre}.csv"), index=False)
    sel.to_csv(os.path.join("results", "dqn", f"{nombre}_seleccion.csv"), index=False)
    pd.concat([c for _, _, c in salidas]).to_csv(os.path.join("results", "dqn", f"{nombre}_curvas.csv"), index=False)

    por_semilla = test.groupby("semilla")[["ahorro", "pct_techo"]].mean()
    entreno = 100 * sel.groupby("semilla")["ahorro"].mean()
    print("\nAhorro (media de los bloques):")
    for s, f in por_semilla.iterrows():
        print(f"  semilla {s}: test {100 * f['ahorro']:5.1f} %  ({100 * f['pct_techo']:5.1f} % del techo)   "
              f"entrenamiento {entreno[s]:5.1f} %")
    print(f"  MEDIA:     test {100 * por_semilla['ahorro'].mean():5.1f} % ± {100 * por_semilla['ahorro'].std(ddof=0):.1f}"
          f"  ({100 * por_semilla['pct_techo'].mean():5.1f} % del techo)   entrenamiento {entreno.mean():5.1f} %")
    print(f"\nGuardado en results/dqn/{nombre}*.csv y models/dqn/")


if __name__ == "__main__":
    main()
