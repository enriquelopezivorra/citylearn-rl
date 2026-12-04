"""¿Qué variables del estado sirven para decidir? (justifica el estado del Q-learning)

Idea: el techo perfecto conoce la decisión óptima en cada hora. Recogemos sus
decisiones en los bloques de ENTRENAMIENTO (los de test no se miran) y medimos
qué variables ayudan a predecirlas:

  - información mutua (IM): cuánto dice una variable sobre la decisión óptima
  - importancia en un árbol de decisión que imita al techo
  - correlación entre variables: si dos van casi siempre juntas (> 0,85), una es redundante

Uso:
    python scripts/analisis_variables.py configs/base.yaml

Salidas:
    results/analisis_variables.csv     IM, correlación e importancia de cada variable
    results/variables_redundantes.csv  pares de variables con |correlación| > 0,85
    figures/analisis_variables.png     figura para la memoria
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.entorno import cargar_config, crear_entorno  # noqa: E402
from src.techo import PoliticaHorizonte, cargar_datos  # noqa: E402

UMBRAL_REDUNDANCIA = 0.85


def decisiones_del_techo(cfg):
    """Ejecuta el techo perfecto en los bloques de entrenamiento y guarda (estado, acción óptima)."""
    filas = []
    for bloque in cfg["bloques_entrenamiento"]:
        print(f"techo en el bloque {bloque} ...", flush=True)
        entorno = crear_entorno(cfg, bloque, info="24h")
        datos = cargar_datos(entorno, cfg["eficiencia_modelo_lp"])
        politica = PoliticaHorizonte(entorno, datos, H=None)
        estado, _ = entorno.reset()
        terminado = False
        while not terminado:
            accion = politica(estado)
            fila = dict(zip(entorno.nombres, map(float, estado)))
            fila["accion_optima"] = accion
            filas.append(fila)
            estado, _, terminado, _, _ = entorno.step(accion)
    return pd.DataFrame(filas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    datos = decisiones_del_techo(cfg)
    y = datos.pop("accion_optima")
    X = datos
    X["hour"] = X["hour"] % 24
    X["neto"] = X["non_shiftable_load"] - X["solar_generation"]   # lo que habría que comprar sin batería

    im = mutual_info_regression(X, y, random_state=0)
    arbol = DecisionTreeRegressor(max_depth=6, min_samples_leaf=50, random_state=0).fit(X, y)
    tabla = pd.DataFrame({
        "variable": X.columns,
        "informacion_mutua": im,
        "correlacion_con_accion": X.corrwith(y).to_numpy(),
        "importancia_arbol": arbol.feature_importances_,
    }).sort_values("informacion_mutua", ascending=False)
    tabla.to_csv("results/analisis_variables.csv", index=False)

    corr = X.corr().abs()
    pares = [(a, b, corr.loc[a, b])
             for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]
             if corr.loc[a, b] > UMBRAL_REDUNDANCIA]
    pd.DataFrame(pares, columns=["variable_1", "variable_2", "correlacion"]).to_csv(
        "results/variables_redundantes.csv", index=False)

    print(f"\nR² del árbol (cuánto consigue imitar al techo): {arbol.score(X, y):.2f}\n")
    print(tabla.round(3).to_string(index=False))
    print(f"\nPares redundantes (|correlación| > {UMBRAL_REDUNDANCIA}):")
    for a, b, c in pares:
        print(f"  {a}  <->  {b}   {c:.2f}")

    fig, ax = plt.subplots(figsize=(7, 8))
    t = tabla.iloc[::-1]
    ax.barh(t["variable"], t["informacion_mutua"], color="#2a78d6", height=0.6)
    ax.set_xlabel("Información mutua con la acción óptima")
    ax.set_title("¿Qué variables ayudan a decidir?\n(decisiones del techo perfecto, bloques de entrenamiento)", fontsize=11)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("figures/analisis_variables.png", dpi=150)
    print("\nGuardado: results/analisis_variables.csv, results/variables_redundantes.csv, "
          "figures/analisis_variables.png")


if __name__ == "__main__":
    main()
