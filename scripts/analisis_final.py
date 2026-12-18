"""Tres análisis para explicar los resultados (usa los modelos ya entrenados; no entrena nada).

  A. Un día en la vida de la batería: precio, consumo neto y carga de la batería hora a hora,
     con el techo, la regla de autoconsumo y el DQN con futuro.
  B. Qué hace el DQN que la regla no hace: cuándo se aparta de la regla, si compra energía de la
     red para guardarla, a qué precio la compra y cuánto ahorra de más.
  C. El ahorro en dinero al año.

Uso:
    python scripts/analisis_final.py configs/base.yaml

Guarda:
    figures/f5_un_dia.png
    figures/f6_dqn_frente_regla.png
    results/experimento/analisis_final.csv   las cifras de B y C
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.baselines import autoconsumo  # noqa: E402
from src.dqn import Escalador, crear_red, n_salidas, valor_accion  # noqa: E402
from src.entorno import cargar_config, crear_entorno  # noqa: E402
from src.evaluar import ejecutar_politica  # noqa: E402
from src.techo import PoliticaHorizonte, cargar_datos  # noqa: E402

CARPETA = os.path.join("results", "experimento")
MODELO_DQN = os.path.join("models", "experimento", "dqn", "24h_tasa_aprendizaje=0.0003_gamma=0.97_s{}.pt")
AZUL, NARANJA, GRIS = "#2a78d6", "#eb6834", "#898781"
TINTA, TINTA_SUAVE, REJILLA = "#0b0b0b", "#52514e", "#e1e0d9"
BLOQUE_DIA, DIA = 8, 10            # bloque de test de abril, día 11 del bloque
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": TINTA_SUAVE,
    "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8,
})


def cargar_dqn(semilla):
    m = torch.load(MODELO_DQN.format(semilla), weights_only=False)
    hp = m["hp"]
    red = crear_red(len(m["media"]), n_salidas(hp), hp["neuronas"])
    red.load_state_dict(m["red"])
    red.eval()
    return red, Escalador(m["media"], m["desviacion"]), m["acciones"], hp


def recorrer(entorno, decidir):
    """Juega un bloque y apunta, hora a hora, lo que pasa. decidir(estado) -> (acción, etiqueta)."""
    n = entorno.nombres
    filas = []

    def politica(estado):
        accion, tipo = decidir(estado)
        neto = estado[n.index("non_shiftable_load")] - estado[n.index("solar_generation")]
        filas.append({"hora": int(estado[n.index("hour")]) % 24, "precio": estado[n.index("electricity_pricing")],
                      "neto": neto, "bateria": estado[n.index("electrical_storage_soc")],
                      "accion": float(np.clip(accion, -1, 1)), "tipo": tipo,
                      "regla": autoconsumo(estado, n, 0.12)})
        return accion

    coste = ejecutar_politica(entorno, politica)["coste"]
    return pd.DataFrame(filas), coste


def decisor_dqn(red, escalador, acciones, hp, nombres):
    def decidir(estado):
        with torch.no_grad():
            a = int(red(torch.as_tensor(escalador(estado)).unsqueeze(0)).argmax())
        tipo = "autoconsumo" if a == len(acciones) else "fija"
        return valor_accion(a, acciones, estado, nombres, hp), tipo
    return decidir


def figura_un_dia(cfg):
    trayectorias = {}
    e = crear_entorno(cfg, BLOQUE_DIA, info="24h")
    politica = PoliticaHorizonte(e, cargar_datos(e, cfg["eficiencia_modelo_lp"]), H=None)
    trayectorias["Techo"], _ = recorrer(e, lambda s: (politica(s), "lp"))
    e = crear_entorno(cfg, BLOQUE_DIA, info="24h")
    trayectorias["Regla de autoconsumo"], _ = recorrer(e, lambda s: (autoconsumo(s, e.nombres, 0.12), "regla"))
    red, esc, acc, hp = cargar_dqn(0)
    e = crear_entorno(cfg, BLOQUE_DIA, info="24h")
    trayectorias["DQN con futuro"], _ = recorrer(e, decisor_dqn(red, esc, acc, hp, e.nombres))

    dia = slice(24 * DIA, 24 * DIA + 24)
    base = trayectorias["Techo"].iloc[dia].reset_index(drop=True)
    horas = np.arange(24)
    fig, ejes = plt.subplots(3, 1, figsize=(7.5, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1.4]})
    ejes[0].step(horas, base["precio"], where="mid", color=TINTA, linewidth=1.8)
    ejes[0].set_ylabel("Precio ($/kWh)")
    ejes[0].set_title("Un día de abril (bloque de test), hora a hora", fontsize=10, color=TINTA, loc="left")
    colores = np.where(base["neto"] < 0, "#1baf7a", GRIS)
    ejes[1].bar(horas, base["neto"], color=colores, width=0.8)
    ejes[1].axhline(0, color="#c3c2b7", linewidth=1)
    ejes[1].set_ylabel("Consumo neto\n(kWh)")
    ejes[1].annotate("verde = sobra sol", (0.01, 0.85), xycoords="axes fraction", fontsize=8, color="#1baf7a")
    for (nombre, color, estilo, ancho) in [("Regla de autoconsumo", GRIS, "-", 2.5), ("DQN con futuro", AZUL, "-", 4),
                                           ("Techo", TINTA, "--", 1.5)]:
        t = trayectorias[nombre].iloc[dia].reset_index(drop=True)
        ejes[2].plot(horas, 100 * t["bateria"], color=color, linestyle=estilo, linewidth=ancho, label=nombre)
    ejes[2].set_ylabel("Carga de la batería\nal empezar la hora (%)")
    ejes[2].set_ylim(-5, 105)
    ejes[2].legend(frameon=False, fontsize=8, loc="upper left")
    ejes[2].set_xticks(range(0, 24, 2))
    ejes[2].set_xlabel("Hora del día")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "f5_un_dia.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def analisis_dqn_frente_regla(cfg):
    sin_bateria, filas = {}, []
    for semilla in range(3):
        red, esc, acc, hp = cargar_dqn(semilla)
        for b in cfg["bloques_test"]:
            e = crear_entorno(cfg, b, info="24h")
            t, coste = recorrer(e, decisor_dqn(red, esc, acc, hp, e.nombres))
            t["semilla"], t["bloque"], t["coste_bloque"] = semilla, b, coste
            filas.append(t)
    d = pd.concat(filas)
    reglas = []
    for b in cfg["bloques_test"]:
        e = crear_entorno(cfg, b, info="24h")
        t, coste = recorrer(e, lambda s, n=e.nombres: (autoconsumo(s, n, 0.12), "regla"))
        t["bloque"], t["coste_bloque"] = b, coste
        reglas.append(t)
        sin_bateria[b] = ejecutar_politica(crear_entorno(cfg, b, info="24h"), lambda s: 0.0)["coste"]
    r = pd.concat(reglas)

    def compra_red(t):
        """kWh que se cargan desde la red (lo que se carga por encima del sol que sobra)."""
        carga = 5 * t["accion"].clip(lower=0)
        sobra = (-t["neto"]).clip(lower=0)
        return (carga - sobra).clip(lower=0)

    d["compra_para_guardar"] = compra_red(d)
    r["compra_para_guardar"] = compra_red(r)
    # Se aparta de la regla si hace otra cosa que sí cambia algo (descargar con la batería vacía no cuenta)
    sin_efecto = (d["bateria"] < 0.02) & (d["accion"] <= 0) & (d["regla"] <= 0)
    d["se_aparta"] = (d["tipo"] == "fija") & ((d["accion"] - d["regla"]).abs() > 0.05) & ~sin_efecto

    horas_aparta = d.groupby("hora")["se_aparta"].mean()
    kwh_red = d.groupby("semilla")["compra_para_guardar"].sum().mean()
    precio_compra = (d["compra_para_guardar"] * d["precio"]).sum() / d["compra_para_guardar"].sum()
    descarga = 5 * (-d["accion"]).clip(lower=0)
    precio_descarga = (descarga * d["precio"]).sum() / descarga.sum()

    factura_sin = sum(sin_bateria.values())
    factura_dqn = d.groupby("semilla").apply(lambda g: g.groupby("bloque")["coste_bloque"].first().sum()).mean()
    factura_regla = r.groupby("bloque")["coste_bloque"].first().sum()

    # C. Dinero al año: factura sin batería de los 12 bloques × ahorro medido en test
    factura_anual = 0.0
    for b in cfg["bloques_entrenamiento"] + cfg["bloques_test"]:
        factura_anual += ejecutar_politica(crear_entorno(cfg, b, info="sin_futuro"), lambda s: 0.0)["coste"]
    resumen = pd.read_csv(os.path.join(CARPETA, "resumen.csv"))
    ref = pd.read_csv(os.path.join("results", "referencias.csv"))
    ahorros = {"Techo": ref[ref["metodo"] == "techo_perfecto"]["ahorro"].mean(),
               "DQN con futuro": resumen[(resumen["metodo"] == "dqn") & (resumen["info"] == "24h")]["ahorro"].iloc[0],
               "Regla de autoconsumo": resumen[resumen["metodo"] == "regla_autoconsumo"]["ahorro"].iloc[0],
               "Q-learning sin futuro": resumen[(resumen["metodo"] == "qlearning") & (resumen["info"] == "sin_futuro")]["ahorro"].iloc[0]}

    cifras = {
        "horas_que_sigue_la_regla_pct": 100 * (d["tipo"] == "autoconsumo").mean(),
        "horas_que_se_aparta_de_la_regla_pct": 100 * d["se_aparta"].mean(),
        "horas_fija_sin_efecto_pct": 100 * ((d["tipo"] == "fija") & ~d["se_aparta"]).mean(),
        "kwh_comprados_para_guardar_dqn_4_meses": kwh_red,
        "kwh_comprados_para_guardar_regla_4_meses": r["compra_para_guardar"].sum(),
        "precio_medio_al_comprar_para_guardar": precio_compra,
        "precio_medio_al_descargar": precio_descarga,
        "factura_test_sin_bateria": factura_sin,
        "factura_test_regla": factura_regla,
        "factura_test_dqn": factura_dqn,
        "ahorro_extra_dqn_frente_regla_4_meses": factura_regla - factura_dqn,
        "factura_anual_sin_bateria": factura_anual,
    }
    for nombre, a in ahorros.items():
        cifras[f"ahorro_anual_estimado_{nombre}"] = a * factura_anual
    pd.Series(cifras).to_csv(os.path.join(CARPETA, "analisis_final.csv"), header=["valor"])

    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.3))
    ejes[0].bar(horas_aparta.index, 100 * horas_aparta.values, color=AZUL, width=0.8)
    ejes[0].set_xlabel("Hora del día")
    ejes[0].set_ylabel("Horas en que se aparta\nde la regla (%)")
    ejes[0].set_xticks(range(0, 24, 4))
    ejes[0].grid(axis="x", visible=False)
    ejes[0].set_title("¿Cuándo no sigue la regla el DQN?", fontsize=10, color=TINTA, loc="left")
    precio_hora = d.groupby("hora")["precio"].mean()
    compra_hora = d.groupby("hora")["compra_para_guardar"].sum() / 3
    ejes[1].bar(compra_hora.index, compra_hora.values, color=AZUL, width=0.8, label="kWh comprados para guardar")
    ejes[1].set_xlabel("Hora del día")
    ejes[1].set_ylabel("kWh comprados para guardar\n(4 meses de test)")
    ejes[1].set_xticks(range(0, 24, 4))
    ejes[1].grid(axis="x", visible=False)
    ejes[1].set_title(f"Compra de la red para guardar (a {precio_compra:.3f} $/kWh de media)".replace(".", ","), fontsize=10,
                      color=TINTA, loc="left")
    hora_barata = int(precio_hora.idxmin())
    ejes[1].annotate(f"hora más barata de media: {hora_barata} h", (0.02, 0.9), xycoords="axes fraction",
                     fontsize=8, color=TINTA_SUAVE)
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "f6_dqn_frente_regla.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return cifras


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    torch.set_num_threads(2)
    figura_un_dia(cfg)
    cifras = analisis_dqn_frente_regla(cfg)
    for k, v in cifras.items():
        print(f"  {k:48s} {v:10.3f}")
    print("\nGuardado: figures/f5_un_dia.png, figures/f6_dqn_frente_regla.png, results/experimento/analisis_final.csv")


if __name__ == "__main__":
    main()
