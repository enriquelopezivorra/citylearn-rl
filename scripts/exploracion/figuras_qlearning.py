"""Figuras del Q-learning, leyendo los resultados de results/qlearning/ (nunca a mano).

Uso:
    python scripts/figuras_qlearning.py configs/base.yaml
    python scripts/figuras_qlearning.py configs/base.yaml --politica mediana_n_acciones=7

Guarda:
    figures/qlearning_curvas.png    curvas de aprendizaje de las tres tablas (media de 5 semillas)
    figures/qlearning_barridos.png  ahorro en test frente a N y frente a gamma
    figures/qlearning_politica.png  mapa de la política: acción media por hora y carga de la batería
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.entorno import cargar_config, crear_entorno  # noqa: E402
from src.evaluar import ejecutar_politica  # noqa: E402
from src.qlearning import crear_acciones, discretizar  # noqa: E402

CARPETA = os.path.join("results", "qlearning")
AZUL, NARANJA, VERDE = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA_SUAVE, REJILLA = "#0b0b0b", "#52514e", "#e1e0d9"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": TINTA_SUAVE,
    "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8,
})


def ahorro_por_semilla(nombre):
    """Ahorro en test (media de los 4 bloques) de cada semilla, en %."""
    d = pd.read_csv(os.path.join(CARPETA, f"{nombre}.csv"))
    return 100 * d.groupby("semilla")["ahorro"].mean()


def figura_curvas():
    fig, ax = plt.subplots(figsize=(7, 3.8))
    finales = []
    for nombre, etiqueta, color in [("pequeña", "Tabla pequeña (480)", VERDE),
                                    ("mediana", "Tabla mediana (5 760)", AZUL),
                                    ("grande", "Tabla grande (23 040)", NARANJA)]:
        c = pd.read_csv(os.path.join(CARPETA, f"{nombre}_curvas.csv"))
        tabla = c.pivot(index="episodio", columns="semilla", values="ahorro")
        suave = tabla.rolling(40).mean()          # media móvil de 40 episodios
        media, desv = suave.mean(axis=1), suave.std(axis=1, ddof=0)
        ax.fill_between(media.index, media - desv, media + desv, color=color, alpha=0.15, linewidth=0)
        ax.plot(media.index, media, color=color, linewidth=2)
        finales.append([media.iloc[-1], etiqueta])
    # Etiquetas al final de cada línea, separadas al menos 4 $ para que no se pisen
    finales.sort()
    for i in range(1, len(finales)):
        finales[i][0] = max(finales[i][0], finales[i - 1][0] + 4)
    for y, etiqueta in finales:
        ax.annotate(etiqueta, (2400, y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TINTA, annotation_clip=False)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xlabel("Episodio de entrenamiento (1 episodio = 1 mes)")
    ax.set_ylabel("Ahorro por episodio ($)")
    ax.set_title("Curvas de aprendizaje del Q-learning (media de 5 semillas ± desv.)", fontsize=11, color=TINTA, loc="left")
    ax.set_xlim(0, 2400)
    fig.subplots_adjust(right=0.74)
    fig.savefig(os.path.join("figures", "qlearning_curvas.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_barridos(regla):
    barridos = [
        ("Número de acciones N", [3, 5, 7, 9, 11], lambda v: "mediana" if v == 9 else f"mediana_n_acciones={v}", 9),
        ("Factor de descuento γ", [0.9, 0.95, 0.97, 0.99, 0.995], lambda v: "mediana" if v == 0.99 else f"mediana_gamma={v}", 0.99),
    ]
    fig, ejes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, (titulo, valores, nombre, defecto) in zip(ejes, barridos):
        medias, desvs = [], []
        for v in valores:
            s = ahorro_por_semilla(nombre(v))
            medias.append(s.mean())
            desvs.append(s.std(ddof=0))
        x = np.arange(len(valores))
        ax.errorbar(x, medias, yerr=desvs, color=AZUL, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, capsize=3)
        i = valores.index(defecto)
        ax.plot(x[i], medias[i], "o", markersize=12, markerfacecolor="none", markeredgecolor=TINTA, markeredgewidth=1)
        for xi, m in zip(x, medias):
            ax.annotate(f"{m:.1f}", (xi, m), xytext=(7, 3), textcoords="offset points", ha="left", fontsize=8, color=TINTA_SUAVE)
        ax.axhline(regla, color=TINTA_SUAVE, linewidth=1, linestyle="--")
        ax.axhline(0, color="#c3c2b7", linewidth=1)
        ax.set_xticks(x, [str(v) for v in valores])
        ax.set_xlabel(titulo)
        ax.grid(axis="x", visible=False)
    ejes[0].set_ylabel("Ahorro en test (%)")
    ejes[1].annotate(f"Mejor regla ({regla:.1f} %)", (4, regla), xytext=(0, -11), textcoords="offset points",
                     ha="right", fontsize=8, color=TINTA_SUAVE)
    fig.suptitle("Barridos del Q-learning (tabla mediana; media de 5 semillas ± desv.; círculo = valor por defecto)",
                 fontsize=10, color=TINTA, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "qlearning_barridos.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_politica(cfg, nombre, semilla=0):
    """Ejecuta la política aprendida (ε = 0) en los bloques de test y dibuja la acción media
    según la hora del día y la carga de la batería."""
    Q = np.load(os.path.join("models", "qlearning", f"{nombre}_s{semilla}.npy"))
    tabla = {3: "pequeña", 5: "mediana", 6: "grande"}[Q.ndim - 1]
    acciones = crear_acciones(Q.shape[-1])
    filas = []
    for bloque in cfg["bloques_test"]:
        entorno = crear_entorno(cfg, bloque)

        def politica(estado):
            s = discretizar(estado, entorno.nombres, tabla)
            a = acciones[int(np.argmax(Q[s]))]
            filas.append((s[0], s[1], a))
            return a

        ejecutar_politica(entorno, politica)
    d = pd.DataFrame(filas, columns=["hora", "bateria", "accion"])
    mapa = d.pivot_table(index="bateria", columns="hora", values="accion", aggfunc="mean")
    mapa = mapa.reindex(index=range(5), columns=range(24))

    cmap = LinearSegmentedColormap.from_list("div", [NARANJA, "#f0efec", AZUL])
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    im = ax.imshow(np.ma.masked_invalid(mapa.to_numpy()), cmap=cmap, vmin=-1, vmax=1, aspect="auto", origin="lower")
    ax.set_xticks(range(0, 24, 2))
    ax.set_yticks(range(5), ["0–20 %", "20–40 %", "40–60 %", "60–80 %", "80–100 %"])
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Carga de la batería")
    ax.grid(False)
    barra = fig.colorbar(im, ax=ax, ticks=[-1, 0, 1], fraction=0.04, pad=0.02)
    barra.ax.set_yticklabels(["descargar", "nada", "cargar"])
    ax.set_title(f"Mapa de la política del Q-learning ({nombre}, semilla {semilla}; acción media en los bloques de test; "
                 "blanco = no visitado)", fontsize=9, color=TINTA, loc="left")
    fig.savefig(os.path.join("figures", "qlearning_politica.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--politica", default="mediana", help="configuración para el mapa de la política")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    os.makedirs("figures", exist_ok=True)

    ref = pd.read_csv(os.path.join("results", "referencias.csv"))
    ref = ref[ref["semilla"] == 0]
    mejor_regla = 100 * ref[ref["metodo"] == "regla_precio"]["ahorro"].mean()

    figura_curvas()
    figura_barridos(mejor_regla)
    figura_politica(cfg, args.politica)
    print("Guardado: figures/qlearning_curvas.png, figures/qlearning_barridos.png, figures/qlearning_politica.png")


if __name__ == "__main__":
    main()
