"""Lanza seguidos todos los entrenamientos del DQN y del Double DQN (para dejarlo toda la noche).

Uso:
    python scripts/barridos_dqn.py
    python scripts/barridos_dqn.py --procesos 4

Cada línea de TRABAJOS es un entrenamiento de 5 semillas con scripts/entrenar_dqn.py.
Si un resultado ya existe en results/dqn/, se salta: si se corta, basta con volver a lanzarlo.
"""
import argparse
import os
import subprocess
import sys
import time

# (nombre con el que se guarda, cambios respecto a configs/dqn.yaml)
TRABAJOS = [
    # Configuración principal (nivel 24h)
    ("dqn", []),
    ("double_dqn", ["doble=true"]),
    # Barrido: tasa de aprendizaje del DQN (0.001 es la de por defecto)
    ("dqn_tasa_aprendizaje=0.0001", ["tasa_aprendizaje=0.0001"]),
    ("dqn_tasa_aprendizaje=0.0003", ["tasa_aprendizaje=0.0003"]),
    ("dqn_tasa_aprendizaje=0.003", ["tasa_aprendizaje=0.003"]),
    ("dqn_tasa_aprendizaje=0.01", ["tasa_aprendizaje=0.01"]),
    # Extra 2: cuánta información del futuro ve la red
    ("dqn_info=sin_futuro", ["info=sin_futuro"]),
    ("dqn_info=base", ["info=base"]),
    ("double_dqn_info=sin_futuro", ["doble=true", "info=sin_futuro"]),
    ("double_dqn_info=base", ["doble=true", "info=base"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--procesos", type=int, default=5)
    args = parser.parse_args()

    t_total = time.time()
    for i, (nombre, cambios) in enumerate(TRABAJOS, start=1):
        if os.path.exists(os.path.join("results", "dqn", f"{nombre}.csv")):
            print(f"[{i}/{len(TRABAJOS)}] {nombre}: ya hecho, lo salto")
            continue
        print(f"\n[{i}/{len(TRABAJOS)}] {nombre}: empezando ({time.strftime('%H:%M')})", flush=True)
        t0 = time.time()
        orden = [sys.executable, os.path.join("scripts", "entrenar_dqn.py"),
                 os.path.join("configs", "base.yaml"), os.path.join("configs", "dqn.yaml"),
                 "--procesos", str(args.procesos)]
        if cambios:
            orden += ["--cambiar", *cambios]
        subprocess.run(orden, check=True)
        print(f"[{i}/{len(TRABAJOS)}] {nombre}: terminado en {(time.time() - t0) / 60:.0f} min", flush=True)

    print(f"\nTodo terminado en {(time.time() - t_total) / 3600:.1f} h")


if __name__ == "__main__":
    main()
