"""Mueve los experimentos previos a carpetas exploracion/ (se ejecuta una sola vez).

Uso:
    python scripts/reorganizar.py
    git add -A
    git commit -m "Repositorio ordenado: experimentos previos en exploracion/"
"""
import os
import shutil

MOVER = {
    "results": ["qlearning", "dqn", "qlearning_seleccion.csv", "tabla_final.csv", "tabla_final.tex"],
    "models": ["qlearning", "dqn"],
    "figures": ["comparativa_final.png", "curvas_comparadas.png", "dqn_barrido_tasa.png", "nivel_informacion.png",
                "qlearning_barridos.png", "qlearning_curvas.png", "qlearning_politica.png"],
    "scripts": ["barridos_qlearning.py", "barridos_dqn.py", "entrenar_qlearning.py", "entrenar_dqn.py",
                "seleccion_qlearning.py", "figuras_qlearning.py", "figuras_finales.py", "afinar_reglas.py"],
}

for carpeta, nombres in MOVER.items():
    destino = os.path.join(carpeta, "exploracion")
    os.makedirs(destino, exist_ok=True)
    for nombre in nombres:
        origen = os.path.join(carpeta, nombre)
        if os.path.exists(origen):
            shutil.move(origen, os.path.join(destino, nombre))
            print(f"movido: {origen} -> {destino}")

# Los scripts movidos están un nivel más abajo: se corrige la ruta a src/
for nombre in os.listdir(os.path.join("scripts", "exploracion")):
    ruta = os.path.join("scripts", "exploracion", nombre)
    texto = open(ruta, encoding="utf-8").read()
    texto = texto.replace('os.path.join(os.path.dirname(__file__), "..")', 'os.path.join(os.path.dirname(__file__), "..", "..")')
    open(ruta, "w", encoding="utf-8").write(texto)
print("Hecho.")
