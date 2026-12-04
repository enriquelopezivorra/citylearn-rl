
import numpy as np
from src.entorno import cargar_config, crear_entorno
from src.evaluar import ejecutar_politica

FORMAS = {"pequeña": (24, 5, 4), "mediana": (24, 5, 4, 3, 4), "grande": (24, 5, 4, 3, 4, 4)}

def discretizar(estado, nombres, tabla="mediana"):
    """Convierte el estado en cajitas. Cuántas, depende de la tabla: pequeña (3), mediana (5) o grande (6)."""
    hora = int(estado[nombres.index("hour")]) % 24
    soc = estado[nombres.index("electrical_storage_soc")]
    casilla_soc = min(int(soc * 5), 4)
    percentil = estado[nombres.index("percentil_24h")]
    casilla_precio = min(int(percentil * 4), 3)
    if tabla == "pequeña":
        return (hora, casilla_soc, casilla_precio)

    # Neto: lo que gasta la casa menos lo que dan las placas -> 3 cajitas
    neto = estado[nombres.index("non_shiftable_load")] - estado[nombres.index("solar_generation")]
    if neto < 0:
        casilla_neto = 0          # sobra sol
    elif neto < 1:
        casilla_neto = 1      # gasta poco
    else:
        casilla_neto = 2        # gasta mucho

    # Horas hasta la hora más cara (0 a 1) -> 4 cajitas
    cara = estado[nombres.index("horas_a_mas_cara")]
    casilla_cara = min(int(cara * 4), 3)
    if tabla == "mediana":
        return (hora, casilla_soc, casilla_precio, casilla_neto, casilla_cara)

    # Horas hasta la hora más barata (0 a 1) -> 4 cajitas
    barata = estado[nombres.index("horas_a_mas_barata")]
    casilla_barata = min(int(barata * 4), 3)
    return (hora, casilla_soc, casilla_precio, casilla_neto, casilla_cara, casilla_barata)

def crear_acciones(n):
    """Devuelve n acciones repartidas por igual entre -1 (descargar a tope) y 1 (cargar a tope).
    n tiene que ser impar para que exista la acción 0 (no hacer nada)."""
    if n % 2 == 0:
        raise ValueError(f"n tiene que ser impar (para que exista el 0), y has puesto {n}")
    return np.linspace(-1, 1, n)

def crear_tabla_q(n_acciones, tabla="mediana"):
    """Tabla Q llena de ceros: una casilla por situación y por acción."""
    return np.zeros(FORMAS[tabla] + (n_acciones,))


def elegir_accion(Q, s, epsilon, rng):
    """ε-greedy: con probabilidad epsilon explora (al azar); si no, aprovecha (la mejor).
    Devuelve la POSICIÓN de la acción (0, 1, ..., n-1), no la acción en sí."""
    n_acciones = Q.shape[-1]
    if rng.random() < epsilon:
        return int(rng.integers(n_acciones))      # explorar
    return int(np.argmax(Q[s]))             # aprovechar

def actualizar(Q, s, a, r, s2, terminado, alfa, gamma):
    """Una actualización de Q-learning.
    s: situación de antes, a: acción tomada (posición), r: recompensa,
    s2: situación de después, terminado: True si era la última hora."""
    if terminado:
        objetivo = r
    else:
        objetivo = r + gamma * np.max(Q[s2])
    Q[s][a] += alfa * (objetivo - Q[s][a])

def entrenar(cfg, hp, semilla):
    """Entrena una tabla Q en los bloques de entrenamiento.
    Devuelve la tabla Q, las acciones y el ahorro ($) de cada episodio (curva de aprendizaje)."""
    rng = np.random.default_rng(semilla)
    acciones = crear_acciones(hp["n_acciones"])
    Q = crear_tabla_q(hp["n_acciones"], hp["tabla"])
    bloques = cfg["bloques_entrenamiento"]
    entornos = {b: crear_entorno(cfg, b, recompensa=hp["recompensa"]) for b in bloques}
    ahorros = []

    for episodio in range(hp["episodios"]):
        # epsilon baja en línea recta de eps_inicio a eps_fin, y luego se queda en eps_fin
        progreso = episodio / (hp["fraccion_exploracion"] * hp["episodios"])
        epsilon = max(hp["eps_fin"], hp["eps_inicio"] - progreso * (hp["eps_inicio"] - hp["eps_fin"]))

        bloque = bloques[episodio % len(bloques)]      # vamos rotando los 8 meses
        entorno = entornos[bloque]
        estado, _ = entorno.reset()
        s = discretizar(estado, entorno.nombres, hp["tabla"])
        terminado = False
        ahorro = 0.0

        while not terminado:
            a = elegir_accion(Q, s, epsilon, rng)
            estado, r, terminado, truncado, _ = entorno.step(acciones[a])
            s2 = discretizar(estado, entorno.nombres, hp["tabla"])
            actualizar(Q, s, a, r, s2, terminado, hp["alfa"], hp["gamma"])
            s = s2
            ahorro += r

        ahorros.append(ahorro)
        if (episodio + 1) % 40 == 0:
            media = np.mean(ahorros[-40:])
            print(f"episodio {episodio + 1:4d}  epsilon {epsilon:.2f}  ahorro medio {media:6.2f} $")

    return Q, acciones, ahorros

def evaluar(cfg, Q, acciones, tabla):
    """Examen: juega los bloques de test con epsilon = 0 (sin explorar) y apunta la factura.
    Devuelve una lista con un diccionario por bloque."""
    rng = np.random.default_rng(0)            # con epsilon = 0 no se usa, pero elegir_accion lo pide
    filas = []
    for bloque in cfg["bloques_test"]:
        entorno = crear_entorno(cfg, bloque)  # recompensa "coste": aquí medimos la factura real

        def politica(estado):
            s = discretizar(estado, entorno.nombres, tabla)
            a = elegir_accion(Q, s, 0, rng)
            return acciones[a]

        resultado = ejecutar_politica(entorno, politica)
        filas.append({"bloque": bloque, "coste": resultado["coste"]})
        print(f"  bloque de test {bloque:2d}: factura {resultado['coste']:.2f} $")
    return filas

if __name__ == "__main__":
    cfg = cargar_config("configs/base.yaml")
    hp = cargar_config("configs/qlearning.yaml")
    hp["episodios"] = 80
    Q, acciones, ahorros = entrenar(cfg, hp, semilla=0)
    evaluar(cfg, Q, acciones, hp["tabla"])