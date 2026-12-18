"""Figuras y tabla final de la memoria, leyendo results/experimento/ (nunca a mano).

Uso:
    python scripts/figuras.py configs/base.yaml configs/experimento.yaml

Guarda:
    results/experimento/tabla_final.csv y .tex   todos los decisores, sin y con futuro, en test
    figures/f1_curvas.png     curvas de aprendizaje (configuración elegida, sin y con futuro) y la regla
    figures/f2_barridos.png   barridos de los tres algoritmos (entrenamiento y test)
    figures/f3_futuro.png     la figura principal: ahorro sin y con futuro de cada decisor
    figures/f4_politica.png   mapa de la política del Q-learning elegido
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.entorno import cargar_config, crear_entorno  # noqa: E402
from src.evaluar import ejecutar_politica  # noqa: E402

CARPETA = os.path.join("results", "experimento")
AZUL, NARANJA, VERDE, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
TINTA, TINTA_SUAVE, REJILLA = "#0b0b0b", "#52514e", "#e1e0d9"
COLOR = {"qlearning": VERDE, "dqn": AZUL, "double_dqn": NARANJA}
NOMBRE = {"qlearning": "Q-learning", "dqn": "DQN", "double_dqn": "Double DQN"}
ALGORITMOS = ["qlearning", "dqn", "double_dqn"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": TINTA_SUAVE,
    "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8,
})


def leer(algoritmo):
    carpeta = os.path.join(CARPETA, algoritmo)
    return pd.concat([pd.read_csv(os.path.join(carpeta, f)) for f in os.listdir(carpeta)
                      if f.endswith(".csv") and not f.endswith("_curva.csv")])


def por_semilla(d, conjunto):
    """Ahorro y % del techo de cada semilla (media de sus bloques), en %."""
    d = d[d["conjunto"] == conjunto]
    return 100 * d.groupby("semilla")[["ahorro", "pct_techo"]].mean()


def coma(v, decimales=1):
    return f"{v:.{decimales}f}".replace(".", "{,}")


# --- Tabla final --------------------------------------------------------------------------

def tabla_final(resumen):
    ref = pd.read_csv(os.path.join("results", "referencias.csv"))
    def fila_ref(metodo):
        r = ref[ref["metodo"] == metodo]
        s = 100 * r.groupby("semilla")[["ahorro", "pct_techo"]].mean()
        return s["ahorro"].mean(), (s["ahorro"].std(ddof=0) if len(s) > 1 else np.nan), s["pct_techo"].mean(), len(s)

    filas = []
    a, d, t, n = fila_ref("techo_perfecto")
    filas.append(("Techo (optimizador)", "todo el bloque", a, d, t, n))
    a, d, t, n = fila_ref("planificador_24h")
    filas.append(("Optimizador", "con futuro (24 h)", a, d, t, n))
    a, d, t, n = fila_ref("planificador_1h")
    filas.append(("Optimizador", "sin futuro (1 h)", a, d, t, n))
    for _, f in resumen.iterrows():
        nombre = "Regla de autoconsumo" if f["metodo"] == "regla_autoconsumo" else NOMBRE[f["metodo"]]
        info = "sin futuro" if f["info"] == "sin_futuro" else "con futuro (24 h)"
        filas.append((nombre, info, 100 * f["ahorro"], 100 * f["desviacion"] if f["semillas"] > 1 else np.nan,
                      100 * f["pct_techo"], int(f["semillas"])))
    a, d, t, n = fila_ref("sin_bateria")
    filas.append(("Sin batería", "—", a, np.nan, t, n))
    a, d, t, n = fila_ref("aleatoria")
    filas.append(("Aleatoria", "—", a, d, np.nan, n))
    tabla = pd.DataFrame(filas, columns=["decisor", "informacion", "ahorro", "desviacion", "pct_techo", "semillas"])
    tabla = tabla.sort_values("ahorro", ascending=False, kind="stable").reset_index(drop=True)
    tabla.round(2).to_csv(os.path.join(CARPETA, "tabla_final.csv"), index=False)

    lineas = [r"\begin{tabular}{llrrr}", r"\toprule",
              r"Decisor & Información & Ahorro (\%) & \% del techo & Semillas \\", r"\midrule"]
    for _, f in tabla.iterrows():
        ahorro = coma(f["ahorro"]) + (f" $\\pm$ {coma(f['desviacion'])}" if not np.isnan(f["desviacion"]) else "")
        techo = coma(f["pct_techo"]) if not np.isnan(f["pct_techo"]) else "---"
        lineas.append(f"{f['decisor']} & {f['informacion']} & {ahorro} & {techo} & {f['semillas']} \\\\")
    lineas += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(CARPETA, "tabla_final.tex"), "w", encoding="utf-8") as fichero:
        fichero.write("\n".join(lineas) + "\n")
    return tabla


# --- Figura 1: curvas de aprendizaje ------------------------------------------------------

def figura_curvas(resumen, regla, umbral):
    # La regla no aprende: su ahorro medio por episodio en los bloques de entrenamiento es una recta
    r = regla[(regla["umbral_precio"] == umbral) & (regla["conjunto"] == "entrenamiento")]
    sin_bateria = r["coste"] / (1 - r["ahorro"])
    ahorro_regla = (sin_bateria - r["coste"]).mean()

    fig, ejes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    for ax, a in zip(ejes, ALGORITMOS):
        for info, estilo, etiqueta in [("sin_futuro", "-", "sin futuro"), ("24h", "--", "con futuro")]:
            nombre = resumen[(resumen["metodo"] == a) & (resumen["info"] == info)]["configuracion"].iloc[0]
            curvas = [pd.read_csv(os.path.join(CARPETA, a, f"{nombre}_s{s}_curva.csv"))["ahorro"] for s in range(3)
                      if os.path.exists(os.path.join(CARPETA, a, f"{nombre}_s{s}_curva.csv"))]
            tabla = pd.concat(curvas, axis=1).rolling(16 if a != "qlearning" else 40).mean()
            media, desv = tabla.mean(axis=1), tabla.std(axis=1, ddof=0)
            x = np.arange(1, len(media) + 1)
            ax.fill_between(x, media - desv, media + desv, color=COLOR[a], alpha=0.15, linewidth=0)
            ax.plot(x, media, color=COLOR[a], linewidth=2, linestyle=estilo, label=etiqueta)
        ax.axhline(ahorro_regla, color=TINTA_SUAVE, linewidth=1, linestyle=":", label="regla de autoconsumo")
        ax.axhline(0, color="#c3c2b7", linewidth=1)
        ax.set_title(NOMBRE[a], fontsize=10, color=TINTA, loc="left")
        ax.set_xlabel("Episodio (1 episodio = 1 mes)")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ejes[0].set_ylabel("Ahorro por episodio ($)")
    fig.suptitle("Curvas de aprendizaje en los bloques de entrenamiento (configuración elegida; media de 3 semillas ± desv.)",
                 fontsize=10, color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "f1_curvas.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# --- Figura 2: barridos -------------------------------------------------------------------

def figura_barridos(exp, resumen):
    fig, ejes = plt.subplots(3, 2, figsize=(8.5, 7.5))
    for fila, a in enumerate(ALGORITMOS):
        d = leer(a)
        d = d[d["info"] == "sin_futuro"]
        fijos = exp[a]["fijos"]
        elegida = resumen[(resumen["metodo"] == a) & (resumen["info"] == "sin_futuro")]["configuracion"].iloc[0]
        for col, (clave, valores) in enumerate(exp[a]["barridos"].items()):
            ax = ejes[fila, col]
            otra = [k for k in exp[a]["barridos"] if k != clave][0]
            for conjunto, estilo, etiqueta in [("entrenamiento", "-", "entrenamiento (elige)"), ("test", "--", "test")]:
                medias, desvs = [], []
                for v in valores:
                    sub = d[(d[f"hp_{clave}"] == v) & (d[f"hp_{otra}"] == fijos[otra])]
                    s = por_semilla(sub, conjunto)["ahorro"]
                    medias.append(s.mean())
                    desvs.append(s.std(ddof=0))
                x = np.arange(len(valores))
                ax.errorbar(x, medias, yerr=desvs, color=COLOR[a], linestyle=estilo, marker="o", markersize=5,
                            markeredgecolor="white", capsize=2, linewidth=1.6, label=etiqueta)
            valor_elegido = d[d["configuracion"] == elegida][f"hp_{clave}"].iloc[0]
            if valor_elegido in valores:
                ax.axvline(valores.index(valor_elegido), color=TINTA_SUAVE, linewidth=0.8, linestyle=":")
            ax.set_xticks(np.arange(len(valores)), [str(v).replace(".", ",") for v in valores], fontsize=8)
            ax.set_xlabel({"n_acciones": "N (acciones fijas)", "gamma": "γ", "tasa_aprendizaje": "tasa de aprendizaje"}[clave])
            ax.grid(axis="x", visible=False)
            if col == 0:
                ax.set_ylabel(f"{NOMBRE[a]}\nahorro (%)")
        ejes[fila, 0].legend(handles=[Line2D([], [], color=COLOR[a], linestyle="-", marker="o", label="entrenamiento (elige)"),
                                      Line2D([], [], color=COLOR[a], linestyle="--", marker="o", label="test")],
                             frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Barridos sin futuro (3 semillas ± desv.; cada barrido con el otro hiperparámetro en su valor por defecto;\n"
                 "línea de puntos = valor de la configuración elegida, la de más ahorro en entrenamiento)",
                 fontsize=10, color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "f2_barridos.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# --- Figura 3: sin futuro frente a con futuro ---------------------------------------------

def figura_futuro(tabla):
    grupos = [("Optimizador", GRIS), ("Q-learning", VERDE), ("DQN", AZUL), ("Double DQN", NARANJA)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ancho = 0.36
    for i, (decisor, color) in enumerate(grupos):
        for j, (info, alfa) in enumerate([("sin futuro", 0.45), ("con futuro (24 h)", 1.0)]):
            f = tabla[(tabla["decisor"] == decisor) & (tabla["informacion"].str.startswith(info.split(" (")[0]))].iloc[0]
            x = i + (j - 0.5) * (ancho + 0.03)
            ax.bar(x, f["ahorro"], width=ancho, color=color, alpha=alfa,
                   yerr=0 if np.isnan(f["desviacion"]) else f["desviacion"],
                   error_kw={"ecolor": TINTA_SUAVE, "capsize": 3, "linewidth": 1})
            ax.annotate(f"{f['ahorro']:.1f}", (x, f["ahorro"]), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8, color=TINTA)
    techo = tabla[tabla["decisor"] == "Techo (optimizador)"]["ahorro"].iloc[0]
    regla = tabla[tabla["decisor"] == "Regla de autoconsumo"]["ahorro"].iloc[0]
    ax.axhline(techo, color=TINTA, linewidth=1, linestyle="--")
    ax.annotate(f"techo ({techo:.1f} %)", (3.4, techo), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=8)
    ax.axhline(regla, color=TINTA_SUAVE, linewidth=1, linestyle=":")
    ax.annotate(f"regla de autoconsumo ({regla:.1f} %)", (1.5, regla), xytext=(0, 3), textcoords="offset points",
                ha="right", fontsize=8, color=TINTA_SUAVE)
    ax.set_xticks(range(len(grupos)), [g for g, _ in grupos])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Ahorro en test (%)")
    ax.set_ylim(0, 40)
    ax.legend(handles=[Patch(color=GRIS, alpha=0.45, label="sin futuro (optimizador: 1 h)"),
                       Patch(color=GRIS, alpha=1.0, label="con futuro (24 h)")],
              frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title("¿Ayuda conocer el futuro? (bloques de test; agentes: 3 semillas ± desv.)", fontsize=10,
                 color=TINTA, loc="left")
    fig.savefig(os.path.join("figures", "f3_futuro.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# --- Figura 4: mapa de la política del Q-learning -----------------------------------------

def figura_politica(cfg, resumen):
    from src import qlearning as ql
    nombre = resumen[(resumen["metodo"] == "qlearning") & (resumen["info"] == "sin_futuro")]["configuracion"].iloc[0]
    d = leer("qlearning")
    hp = {k[3:]: v for k, v in d[d["configuracion"] == nombre].iloc[0].items() if k.startswith("hp_")}
    hp["n_acciones"], hp["accion_autoconsumo"] = int(hp["n_acciones"]), bool(hp["accion_autoconsumo"])
    Q = np.load(os.path.join("models", "experimento", "qlearning", f"{nombre}_s0.npy"))
    acciones = ql.crear_acciones(hp["n_acciones"])
    filas = []
    for bloque in cfg["bloques_test"]:
        entorno = crear_entorno(cfg, bloque, info="sin_futuro")

        def politica(estado):
            s = ql.discretizar(estado, entorno.nombres, "sin_futuro")
            a = int(np.argmax(Q[s]))
            valor = ql.valor_accion(a, acciones, estado, entorno.nombres, hp)
            filas.append((s[0], s[1], valor, a == len(acciones)))
            return valor

        ejecutar_politica(entorno, politica)
    p = pd.DataFrame(filas, columns=["hora", "bateria", "accion", "autoconsumo"])
    accion = p.pivot_table(index="bateria", columns="hora", values="accion", aggfunc="mean").reindex(index=range(5), columns=range(24))
    uso = 100 * p.pivot_table(index="bateria", columns="hora", values="autoconsumo", aggfunc="mean").reindex(index=range(5), columns=range(24))

    fig, ejes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    cmap = LinearSegmentedColormap.from_list("div", [NARANJA, "#f0efec", AZUL])
    im = ejes[0].imshow(np.ma.masked_invalid(accion.to_numpy()), cmap=cmap, vmin=-0.6, vmax=0.6, aspect="auto", origin="lower")
    barra = fig.colorbar(im, ax=ejes[0], ticks=[-0.6, 0, 0.6], fraction=0.04, pad=0.02)
    barra.ax.set_yticklabels(["descargar", "nada", "cargar"])
    ejes[0].set_title("Acción media (fracción de 5 kWh)", fontsize=9, color=TINTA, loc="left")
    cmap2 = LinearSegmentedColormap.from_list("seq", ["#f0efec", VERDE])
    im2 = ejes[1].imshow(np.ma.masked_invalid(uso.to_numpy()), cmap=cmap2, vmin=0, vmax=100, aspect="auto", origin="lower")
    fig.colorbar(im2, ax=ejes[1], fraction=0.04, pad=0.02, label="%")
    ejes[1].set_title("Horas en que elige la acción de autoconsumo (%)", fontsize=9, color=TINTA, loc="left")
    for ax in ejes:
        ax.set_yticks(range(5), ["0–20 %", "20–40 %", "40–60 %", "60–80 %", "80–100 %"])
        ax.set_ylabel("Batería")
        ax.grid(False)
    ejes[1].set_xticks(range(0, 24, 2))
    ejes[1].set_xlabel("Hora del día")
    fig.suptitle(f"Política del Q-learning elegido ({nombre}, semilla 0; bloques de test; blanco = no visitado)",
                 fontsize=9, color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "f4_politica.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("config_experimento")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    exp = cargar_config(args.config_experimento)
    os.makedirs("figures", exist_ok=True)

    resumen = pd.read_csv(os.path.join(CARPETA, "resumen.csv"))
    regla = pd.read_csv(os.path.join(CARPETA, "regla_autoconsumo.csv"))
    umbral = float(resumen[resumen["metodo"] == "regla_autoconsumo"]["configuracion"].iloc[0].split("=")[1])

    tabla = tabla_final(resumen)
    print(tabla.round(1).to_string(index=False))
    figura_curvas(resumen, regla, umbral)
    figura_barridos(exp, resumen)
    figura_futuro(tabla)
    figura_politica(cfg, resumen)
    print("\nGuardado: results/experimento/tabla_final.csv/.tex y figures/f1–f4")


if __name__ == "__main__":
    main()
