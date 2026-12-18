"""Lanza seguidos todos los entrenamientos del Q-learning que faltan (para dejarlo toda la noche).

Uso:
    python scripts/barridos_qlearning.py
    python scripts/barridos_qlearning.py --procesos 4

Cada línea de la lista TRABAJOS es un entrenamiento de 5 semillas con scripts/entrenar_qlearning.py.
Si un resultado ya existe en results/qlearning/, se salta: si se corta (apagón, se suspende el
portátil...), basta con volver a lanzarlo y sigue por donde iba.
"""
import argparse
import os
import subprocess
import sys
import time

# (nombre con el que se guarda, cambios respecto a configs/qlearning.yaml)
TRABAJOS = [
    # Barrido 1: número de acciones N (N = 9 es la configuración principal, ya hecha)
    ("mediana_n_acciones=3", ["n_acciones=3"]),
    ("mediana_n_acciones=5", ["n_acciones=5"]),
    ("mediana_n_acciones=7", ["n_acciones=7"]),
    ("mediana_n_acciones=11", ["n_acciones=11"]),
    # Barrido 2: factor de descuento gamma (gamma = 0.99 es la configuración principal, ya hecha)
    ("mediana_gamma=0.9", ["gamma=0.9"]),
    ("mediana_gamma=0.95", ["gamma=0.95"]),
    ("mediana_gamma=0.97", ["gamma=0.97"]),
    ("mediana_gamma=0.995", ["gamma=0.995"]),
    # Extra 1: tamaño de la tabla (la mediana es la principal, ya hecha)
    ("pequeña", ["tabla=pequeña"]),
    ("grande", ["tabla=grande"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--procesos", type=int, default=5)
    args = parser.parse_args()

    t_total = time.time()
    for i, (nombre, cambios) in enumerate(TRABAJOS, start=1):
        if os.path.exists(os.path.join("results", "qlearning", f"{nombre}.csv")):
            print(f"[{i}/{len(TRABAJOS)}] {nombre}: ya hecho, lo salto")
            continue
        print(f"\n[{i}/{len(TRABAJOS)}] {nombre}: empezando ({time.strftime('%H:%M')})", flush=True)
        t0 = time.time()
        orden = [sys.executable, os.path.join("scripts", "entrenar_qlearning.py"),
                 os.path.join("configs", "base.yaml"), os.path.join("configs", "qlearning.yaml"),
                 "--procesos", str(args.procesos), "--cambiar", *cambios]
        subprocess.run(orden, check=True)
        print(f"[{i}/{len(TRABAJOS)}] {nombre}: terminado en {(time.time() - t0) / 60:.0f} min", flush=True)

    print(f"\nTodo terminado en {(time.time() - t_total) / 3600:.1f} h")


if __name__ == "__main__":
    main()
