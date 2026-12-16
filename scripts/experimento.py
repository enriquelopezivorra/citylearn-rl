"""Experimento completo del trabajo, en un solo comando (configs/experimento.yaml).

    Fase 0  regla de autoconsumo: barrido del umbral (sin futuro), elegido en entrenamiento
    Fase 1  Q-learning, DQN y Double DQN SIN futuro: barridos de dos hiperparámetros cada uno;
            se elige la configuración con más ahorro en los bloques de ENTRENAMIENTO
    Fase 2  la configuración elegida de cada algoritmo, entrenada también CON futuro (nivel 24h)

Uso:
    python scripts/experimento.py configs/base.yaml configs/experimento.yaml --procesos 4

Si se corta, basta con volver a lanzarlo: cada entrenamiento terminado se guarda y se salta.

Guarda en results/experimento/:
    regla_autoconsumo.csv                       barrido del umbral y resultado en test
    <algoritmo>/<configuración>_s<semilla>.csv  coste y ahorro por bloque (test y entrenamiento)
    <algoritmo>/<configuración>_s<semilla>_curva.csv  ahorro de cada episodio de entrenamiento
    seleccion.csv                               ahorro en entrenamiento de cada configuración
    resumen.csv                                 resultado final: cada algoritmo sin y con futuro
y los modelos en models/experimento/.
"""
import argparse
import contextlib
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.baselines import autoconsumo  # noqa: E402
from src.entorno import cargar_config, crear_entorno  # noqa: E402
from src.evaluar import ejecutar_politica  # noqa: E402

CARPETA = os.path.join("results", "experimento")
MODELOS = os.path.join("models", "experimento")
ALGORITMOS = ["qlearning", "dqn", "double_dqn"]


def nombre_config(hp, claves):
    """Nombre de una configuración: el nivel de información y el valor de los hiperparámetros barridos."""
    return "_".join([hp["info"]] + [f"{k}={hp[k]}" for k in claves])


def filas_resultado(evaluaciones, conjunto, sin_bateria, techo):
    filas = []
    for f in evaluaciones:
        b, coste = f["bloque"], f["coste"]
        fila = {"conjunto": conjunto, "bloque": b, "coste": coste, "ahorro": 1 - coste / sin_bateria[b]}
        if b in techo:
            fila["pct_techo"] = (sin_bateria[b] - coste) / (sin_bateria[b] - techo[b])
        filas.append(fila)
    return filas


def trabajo(argumentos):
    """Entrena y evalúa una configuración con una semilla. Escribe sus resultados y su registro."""
    algoritmo, nombre, hp, semilla, cfg, sin_bateria, techo = argumentos
    salida = os.path.join(CARPETA, algoritmo, f"{nombre}_s{semilla}")
    if os.path.exists(salida + ".csv"):
        return algoritmo, nombre, semilla, "ya estaba"
    t0 = time.time()
    with open(salida + ".log", "w", encoding="utf-8") as registro, contextlib.redirect_stdout(registro):
        if algoritmo == "qlearning":
            from src import qlearning as ql
            Q, acciones, ahorros = ql.entrenar(cfg, hp, semilla)
            tabla = ql.tabla_de(hp)
            test = ql.evaluar(cfg, Q, acciones, tabla, hp)
            entreno = ql.evaluar(cfg, Q, acciones, tabla, hp, bloques=cfg["bloques_entrenamiento"])
            np.save(os.path.join(MODELOS, algoritmo, f"{nombre}_s{semilla}.npy"), Q)
        else:
            import torch
            from src import dqn
            torch.set_num_threads(1)                  # cada proceso usa un núcleo
            red, acciones, escalador, ahorros = dqn.entrenar(cfg, hp, semilla)
            test = dqn.evaluar(cfg, red, acciones, escalador, hp)
            entreno = dqn.evaluar(cfg, red, acciones, escalador, hp, bloques=cfg["bloques_entrenamiento"])
            torch.save({"red": red.state_dict(), "media": escalador.media, "desviacion": escalador.desviacion,
                        "acciones": acciones, "hp": hp}, os.path.join(MODELOS, algoritmo, f"{nombre}_s{semilla}.pt"))
    filas = filas_resultado(test, "test", sin_bateria, techo) + filas_resultado(entreno, "entrenamiento", sin_bateria, techo)
    d = pd.DataFrame(filas)
    d["algoritmo"], d["configuracion"], d["semilla"], d["info"] = algoritmo, nombre, semilla, hp["info"]
    d["segundos"] = time.time() - t0
    for clave, valor in hp.items():
        d[f"hp_{clave}"] = valor
    pd.DataFrame({"episodio": np.arange(1, len(ahorros) + 1), "ahorro": ahorros}).to_csv(salida + "_curva.csv", index=False)
    d.to_csv(salida + ".csv", index=False)                    # se escribe al final: marca el trabajo como hecho
    return algoritmo, nombre, semilla, f"{(time.time() - t0) / 60:.0f} min"


def lanzar(trabajos, procesos, fase):
    print(f"\n=== {fase}: {len(trabajos)} entrenamientos ({time.strftime('%H:%M')}) ===", flush=True)
    t0 = time.time()
    with Pool(procesos) as pool:
        for i, (algoritmo, nombre, semilla, estado) in enumerate(pool.imap_unordered(trabajo, trabajos), start=1):
            print(f"  [{i}/{len(trabajos)}] {algoritmo:10s} {nombre:40s} semilla {semilla}: {estado}", flush=True)
    print(f"=== {fase} terminada en {(time.time() - t0) / 3600:.1f} h ===", flush=True)


def leer(algoritmo):
    archivos = [f for f in os.listdir(os.path.join(CARPETA, algoritmo)) if f.endswith(".csv") and not f.endswith("_curva.csv")]
    return pd.concat([pd.read_csv(os.path.join(CARPETA, algoritmo, f)) for f in archivos])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("config_experimento")
    parser.add_argument("--procesos", type=int, default=4)
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    exp = cargar_config(args.config_experimento)
    for a in ALGORITMOS:
        os.makedirs(os.path.join(CARPETA, a), exist_ok=True)
        os.makedirs(os.path.join(MODELOS, a), exist_ok=True)

    bloques = cfg["bloques_entrenamiento"] + cfg["bloques_test"]
    sin_bateria = {b: ejecutar_politica(crear_entorno(cfg, b, info="sin_futuro"), lambda e: 0.0)["coste"] for b in bloques}
    ref = pd.read_csv(os.path.join("results", "referencias.csv"))
    techo = ref[ref["metodo"] == "techo_perfecto"].set_index("bloque")["coste"].to_dict()

    # --- Fase 0: regla de autoconsumo ----------------------------------------------------------
    print("=== Fase 0: barrido del umbral de la regla de autoconsumo ===", flush=True)
    filas = []
    for umbral in exp["regla_autoconsumo"]["umbral_precio"]:
        for b in bloques:
            entorno = crear_entorno(cfg, b, info="sin_futuro")
            coste = ejecutar_politica(entorno, lambda e, n=entorno.nombres, u=umbral: autoconsumo(e, n, u))["coste"]
            conjunto = "test" if b in cfg["bloques_test"] else "entrenamiento"
            fila = filas_resultado([{"bloque": b, "coste": coste}], conjunto, sin_bateria, techo)[0]
            fila["umbral_precio"] = umbral
            filas.append(fila)
    regla = pd.DataFrame(filas)
    regla.to_csv(os.path.join(CARPETA, "regla_autoconsumo.csv"), index=False)
    media = regla[regla["conjunto"] == "entrenamiento"].groupby("umbral_precio")["ahorro"].mean()
    umbral = float(media.idxmax())
    for u, a in media.items():
        print(f"  umbral {u:.2f}: ahorro en entrenamiento {100 * a:5.1f} %{'  <- elegido' if u == umbral else ''}")

    # --- Fase 1: barridos sin futuro -----------------------------------------------------------
    configuraciones = {}
    trabajos = []
    for a in ALGORITMOS:
        base = cargar_config(exp[a]["base"])
        base.update(exp[a]["fijos"], info="sin_futuro", umbral_autoconsumo=umbral)
        claves = list(exp[a]["barridos"])
        vistas = {}
        for clave, valores in exp[a]["barridos"].items():
            for v in valores:
                hp = dict(base, **{clave: v})
                vistas[nombre_config(hp, claves)] = hp           # el valor por defecto sale una sola vez
        configuraciones[a] = (claves, vistas)
        trabajos += [(a, n, hp, s, cfg, sin_bateria, techo) for n, hp in vistas.items() for s in exp["semillas"]]
    lanzar(trabajos, args.procesos, "Fase 1 (barridos sin futuro)")

    # --- Selección con los bloques de entrenamiento --------------------------------------------
    seleccion, elegidas = [], {}
    for a in ALGORITMOS:
        d = leer(a)
        d = d[(d["info"] == "sin_futuro") & (d["conjunto"] == "entrenamiento")]
        por_config = d.groupby(["configuracion", "semilla"])["ahorro"].mean().groupby("configuracion").mean()
        for nombre, ahorro in por_config.items():
            seleccion.append({"algoritmo": a, "configuracion": nombre, "ahorro_entrenamiento": ahorro})
        elegidas[a] = por_config.idxmax()
        print(f"  {a}: elegida {elegidas[a]} ({100 * por_config.max():.1f} % en entrenamiento)")
    pd.DataFrame(seleccion).to_csv(os.path.join(CARPETA, "seleccion.csv"), index=False)

    # --- Fase 2: la configuración elegida, con futuro ------------------------------------------
    trabajos = []
    for a in ALGORITMOS:
        claves, vistas = configuraciones[a]
        hp = dict(vistas[elegidas[a]], info="24h")
        trabajos += [(a, nombre_config(hp, claves), hp, s, cfg, sin_bateria, techo) for s in exp["semillas"]]
    lanzar(trabajos, args.procesos, "Fase 2 (con futuro)")

    # --- Resumen ------------------------------------------------------------------------------
    filas = []
    r = regla[(regla["umbral_precio"] == umbral) & (regla["conjunto"] == "test")]
    filas.append({"metodo": "regla_autoconsumo", "info": "sin_futuro", "configuracion": f"umbral={umbral}",
                  "ahorro": r["ahorro"].mean(), "desviacion": 0.0, "pct_techo": r["pct_techo"].mean(), "semillas": 1})
    for a in ALGORITMOS:
        d = leer(a)
        claves, vistas = configuraciones[a]
        for info in ["sin_futuro", "24h"]:
            nombre = nombre_config(dict(vistas[elegidas[a]], info=info), claves)
            t = d[(d["configuracion"] == nombre) & (d["conjunto"] == "test")]
            por_semilla = t.groupby("semilla")[["ahorro", "pct_techo"]].mean()
            filas.append({"metodo": a, "info": info, "configuracion": nombre, "ahorro": por_semilla["ahorro"].mean(),
                          "desviacion": por_semilla["ahorro"].std(ddof=0), "pct_techo": por_semilla["pct_techo"].mean(),
                          "semillas": len(por_semilla)})
    resumen = pd.DataFrame(filas)
    resumen.to_csv(os.path.join(CARPETA, "resumen.csv"), index=False)
    print("\n=== Resultado final (bloques de test) ===")
    for _, f in resumen.iterrows():
        print(f"  {f['metodo']:18s} {f['info']:11s} ahorro {100 * f['ahorro']:5.1f} % ± {100 * f['desviacion']:.1f}"
              f"   ({100 * f['pct_techo']:5.1f} % del techo)   {f['configuracion']}")


if __name__ == "__main__":
    main()
