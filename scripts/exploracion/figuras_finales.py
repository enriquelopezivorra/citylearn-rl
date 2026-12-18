"""Tabla final y figuras del DQN, leyendo results/ (nunca a mano).

Uso:
    python scripts/figuras_finales.py

Guarda:
    results/tabla_final.csv, results/tabla_final.tex   todos los métodos en los bloques de test
    figures/comparativa_final.png    ahorro de cada método (barras)
    figures/curvas_comparadas.png    curvas de aprendizaje de Q-learning, DQN y Double DQN
    figures/dqn_barrido_tasa.png     ahorro frente a la tasa de aprendizaje
    figures/nivel_informacion.png    ahorro según la información del futuro que ve la red
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AZUL, NARANJA, VERDE, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
TINTA, TINTA_SUAVE, REJILLA = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": TINTA_SUAVE,
    "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8,
})

# Configuraciones finales, elegidas con los bloques de entrenamiento
FINAL_QL = os.path.join("results", "qlearning", "mediana_n_acciones=7")
FINAL_DQN = os.path.join("results", "dqn", "dqn_tasa_aprendizaje=0.0003")
FINAL_DDQN = os.path.join("results", "dqn", "double_dqn_tasa_aprendizaje=0.0003")


def resumen(ruta):
    """Media y desviación entre semillas del ahorro y del % del techo (cada semilla: media de los 4 bloques)."""
    d = pd.read_csv(f"{ruta}.csv")
    s = 100 * d.groupby("semilla")[["ahorro", "pct_techo"]].mean()
    return s["ahorro"].mean(), s["ahorro"].std(ddof=0), s["pct_techo"].mean(), len(s)


def tabla_final():
    ref = pd.read_csv(os.path.join("results", "referencias.csv"))
    filas = []
    for metodo, etiqueta, info in [("techo_perfecto", "Techo perfecto", "todo el bloque"),
                                   ("planificador_24h", "Planificador 24 h", "24 h exactas"),
                                   ("planificador_12h", "Planificador 12 h", "12 h exactas")]:
        r = ref[ref["metodo"] == metodo]
        filas.append((etiqueta, info, 100 * r["ahorro"].mean(), np.nan, 100 * r["pct_techo"].mean(), 1))
    for ruta, etiqueta, info in [(FINAL_DDQN, "Double DQN", "33 variables (nivel 24h)"),
                                 (FINAL_DQN, "DQN", "33 variables (nivel 24h)"),
                                 (FINAL_QL, "Q-learning", "5 variables en cajitas")]:
        m, s, t, n = resumen(ruta)
        filas.append((etiqueta, info, m, s, t, n))
    for metodo, etiqueta, info in [("regla_precio", "Regla por precio", "precio actual"),
                                   ("regla_hora", "Regla por horario", "hora"),
                                   ("regla_percentil_24h", "Regla por percentil 24 h", "resumen 24 h"),
                                   ("sin_bateria", "Sin batería", "—"),
                                   ("aleatoria", "Aleatoria", "—")]:
        r = ref[ref["metodo"] == metodo]
        por_semilla = 100 * r.groupby("semilla")[["ahorro", "pct_techo"]].mean()
        n = len(por_semilla)
        filas.append((etiqueta, info, por_semilla["ahorro"].mean(),
                      por_semilla["ahorro"].std(ddof=0) if n > 1 else np.nan, por_semilla["pct_techo"].mean(), n))
    t = pd.DataFrame(filas, columns=["metodo", "informacion", "ahorro", "desviacion", "pct_techo", "semillas"])
    t.round(2).to_csv(os.path.join("results", "tabla_final.csv"), index=False)

    lineas = [r"\begin{tabular}{llrr}", r"\toprule",
              r"Método & Información & Ahorro (\%) & \% del techo \\", r"\midrule"]
    for _, f in t.iterrows():
        coma = lambda v: f"{v:.1f}".replace(".", "{,}")  # noqa: E731  (coma decimal en español)
        ahorro = coma(f["ahorro"]) + (f" $\\pm$ {coma(f['desviacion'])}" if not np.isnan(f["desviacion"]) else "")
        techo = coma(f["pct_techo"]) if f["metodo"] != "Aleatoria" else "---"
        lineas.append(f"{f['metodo']} & {f['informacion']} & {ahorro} & {techo} \\\\")
    lineas += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join("results", "tabla_final.tex"), "w", encoding="utf-8") as fichero:
        fichero.write("\n".join(lineas) + "\n")
    return t


def figura_comparativa(t):
    t = t[~t["metodo"].isin(["Aleatoria", "Sin batería", "Planificador 12 h"])].iloc[::-1]
    colores = [AZUL if m in ("Double DQN", "DQN", "Q-learning") else GRIS for m in t["metodo"]]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(t))
    ax.barh(y, t["ahorro"], color=colores, height=0.6,
            xerr=t["desviacion"].fillna(0), error_kw={"ecolor": TINTA_SUAVE, "capsize": 3, "linewidth": 1})
    for yi, (a, d) in enumerate(zip(t["ahorro"], t["desviacion"].fillna(0))):
        ax.annotate(f"{a:.1f} %", (max(a, 0) + d, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TINTA)
    ax.set_yticks(y, t["metodo"])
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Ahorro frente a no usar la batería, bloques de test (%)")
    ax.set_title("Comparativa final (azul = agentes de aprendizaje por refuerzo, media de 5 semillas ± desv.)",
                 fontsize=10, color=TINTA, loc="left")
    ax.set_xlim(min(-3, t["ahorro"].min() - 1), 40)
    fig.savefig(os.path.join("figures", "comparativa_final.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_curvas():
    fig, ax = plt.subplots(figsize=(7, 3.8))
    finales = []
    for ruta, etiqueta, color, ventana in [(FINAL_QL, "Q-learning (2400 episodios)", VERDE, 40),
                                           (FINAL_DQN, "DQN (400 episodios)", AZUL, 20),
                                           (FINAL_DDQN, "Double DQN (400 episodios)", NARANJA, 20)]:
        c = pd.read_csv(f"{ruta}_curvas.csv")
        tabla = c.pivot(index="episodio", columns="semilla", values="ahorro").rolling(ventana).mean()
        media, desv = tabla.mean(axis=1), tabla.std(axis=1, ddof=0)
        ax.fill_between(media.index, media - desv, media + desv, color=color, alpha=0.15, linewidth=0)
        ax.plot(media.index, media, color=color, linewidth=2, linestyle="--" if "Double" in etiqueta else "-")
        finales.append([media.index[-1], media.iloc[-1], etiqueta])
    for x, y, etiqueta in finales:
        ax.annotate(etiqueta, (x, y), xytext=(6, 6 if "Double" in etiqueta else -8), textcoords="offset points",
                    fontsize=9, color=TINTA, annotation_clip=False)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Episodio de entrenamiento (escala logarítmica; 1 episodio = 1 mes)")
    ax.set_ylabel("Ahorro por episodio ($)")
    ax.set_title("Curvas de aprendizaje (media de 5 semillas ± desv.)", fontsize=11, color=TINTA, loc="left")
    fig.subplots_adjust(right=0.75)
    fig.savefig(os.path.join("figures", "curvas_comparadas.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_barrido_tasa():
    tasas = [0.0001, 0.0003, 0.001, 0.003, 0.01]
    nombre = lambda t: "dqn" if t == 0.001 else f"dqn_tasa_aprendizaje={t}"   # noqa: E731
    medias, desvs = zip(*[resumen(os.path.join("results", "dqn", nombre(t)))[:2] for t in tasas])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.errorbar(tasas, medias, yerr=desvs, color=AZUL, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, capsize=3, label="DQN")
    m, s, _, _ = resumen(FINAL_DDQN)
    m2, s2, _, _ = resumen(os.path.join("results", "dqn", "double_dqn"))
    ax.errorbar([0.0003, 0.001], [m, m2], yerr=[s, s2], color=NARANJA, linestyle="none", marker="s",
                markersize=7, markeredgecolor="white", markeredgewidth=1.5, capsize=3, label="Double DQN")
    for x, y in zip(tasas, medias):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(7, 3), textcoords="offset points", fontsize=8, color=TINTA_SUAVE)
    ax.set_xscale("log")
    ax.set_xticks(tasas, ["0,0001", "0,0003", "0,001", "0,003", "0,01"])
    ax.minorticks_off()
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xlabel("Tasa de aprendizaje")
    ax.set_ylabel("Ahorro en test (%)")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Barrido de la tasa de aprendizaje (5 semillas ± desv.)", fontsize=10, color=TINTA, loc="left")
    fig.savefig(os.path.join("figures", "dqn_barrido_tasa.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_informacion():
    niveles = [("sin_futuro", "sin futuro\n(13 variables)"), ("base", "base\n(28)"), ("24h", "24h\n(33)")]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ancho = 0.36
    for i, (prefijo, etiqueta, color) in enumerate([("dqn", "DQN", AZUL), ("double_dqn", "Double DQN", NARANJA)]):
        medias, desvs = [], []
        for nivel, _ in niveles:
            nombre = prefijo if nivel == "24h" else f"{prefijo}_info={nivel}"
            m, s, _, _ = resumen(os.path.join("results", "dqn", nombre))
            medias.append(m)
            desvs.append(s)
        x = np.arange(len(niveles)) + (i - 0.5) * (ancho + 0.02)
        ax.bar(x, medias, width=ancho, color=color, label=etiqueta, yerr=desvs,
               error_kw={"ecolor": TINTA_SUAVE, "capsize": 3, "linewidth": 1})
        for xi, m in zip(x, medias):
            ax.annotate(f"{m:.1f}", (xi, 1), ha="center", fontsize=8, color="white")
    ax.set_xticks(np.arange(len(niveles)), [e for _, e in niveles])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Ahorro en test (%)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_ylim(0, 24)
    ax.set_title("Información del futuro que ve la red (tasa 0,001; 5 semillas ± desv.)", fontsize=10,
                 color=TINTA, loc="left")
    fig.savefig(os.path.join("figures", "nivel_informacion.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs("figures", exist_ok=True)
    t = tabla_final()
    print(t.round(1).to_string(index=False))
    figura_comparativa(t)
    figura_curvas()
    figura_barrido_tasa()
    figura_informacion()
    print("\nGuardado: results/tabla_final.csv/.tex y 4 figuras en figures/")


if __name__ == "__main__":
    main()
