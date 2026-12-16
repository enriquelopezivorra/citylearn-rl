"""Q-learning tabular para gestionar la batería (programado sin librerías de RL).

El estado se discretiza en cajitas, la acción en N valores entre -1 y 1 (más, si se pide, la
acción "hacer autoconsumo"), y la tabla Q se aprende con ε-greedy y la regla de Q-learning.
"""
import numpy as np

from src.baselines import autoconsumo
from src.entorno import cargar_config, crear_entorno
from src.evaluar import ejecutar_politica


FORMAS = {"sin_futuro": (24, 5, 4, 3), "pequeña": (24, 5, 4), "mediana": (24, 5, 4, 3, 4),
          "grande": (24, 5, 4, 3, 4, 4)}

# Cuartiles del precio en los bloques de entrenamiento (para la tabla sin futuro)
CUARTILES_PRECIO = [0.13, 0.168, 0.2078]


def tabla_de(hp):
    """Tabla que corresponde a la configuración: sin futuro -> "sin_futuro"; con futuro -> la del YAML."""
    return "sin_futuro" if hp.get("info") == "sin_futuro" else hp["tabla"]


def discretizar(estado, nombres, tabla="mediana"):
    """Convierte el estado en cajitas. Cuántas, depende de la tabla: sin_futuro (4), pequeña (3), mediana (5) o grande (6)."""
    hora = int(estado[nombres.index("hour")]) % 24
    soc = estado[nombres.index("electrical_storage_soc")]
    casilla_soc = min(int(soc * 5), 4)
    neto = estado[nombres.index("non_shiftable_load")] - estado[nombres.index("solar_generation")]
    casilla_neto = 0 if neto < 0 else (1 if neto < 1 else 2)     # sobra sol / gasta poco / gasta mucho
    if tabla == "sin_futuro":
        # Sin futuro: el precio actual en 4 cajitas (cuartiles del entrenamiento)
        casilla_precio_actual = int(np.searchsorted(CUARTILES_PRECIO, estado[nombres.index("electricity_pricing")]))
        return (hora, casilla_soc, casilla_precio_actual, casilla_neto)

    percentil = estado[nombres.index("percentil_24h")]
    casilla_precio = min(int(percentil * 4), 3)
    if tabla == "pequeña":
        return (hora, casilla_soc, casilla_precio)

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

def n_columnas(hp):
    """Columnas de la tabla: las N acciones fijas, más una si se añade la de autoconsumo."""
    return hp["n_acciones"] + (1 if hp.get("accion_autoconsumo", False) else 0)


def valor_accion(a, acciones, estado, nombres, hp):
    """Convierte la posición elegida en la acción para CityLearn (la última puede ser el autoconsumo)."""
    if a < len(acciones):
        return acciones[a]
    return autoconsumo(estado, nombres, hp["umbral_autoconsumo"])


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
    tabla = tabla_de(hp)
    Q = crear_tabla_q(n_columnas(hp), tabla)
    bloques = cfg["bloques_entrenamiento"]
    entornos = {b: crear_entorno(cfg, b, info=hp.get("info"), recompensa=hp["recompensa"]) for b in bloques}
    ahorros = []

    for episodio in range(hp["episodios"]):
        # epsilon baja en línea recta de eps_inicio a eps_fin, y luego se queda en eps_fin
        progreso = episodio / (hp["fraccion_exploracion"] * hp["episodios"])
        epsilon = max(hp["eps_fin"], hp["eps_inicio"] - progreso * (hp["eps_inicio"] - hp["eps_fin"]))

        bloque = bloques[episodio % len(bloques)]      # vamos rotando los 8 meses
        entorno = entornos[bloque]
        estado, _ = entorno.reset()
        s = discretizar(estado, entorno.nombres, tabla)
        terminado = False
        ahorro = 0.0

        while not terminado:
            a = elegir_accion(Q, s, epsilon, rng)
            estado, r, terminado, truncado, _ = entorno.step(valor_accion(a, acciones, estado, entorno.nombres, hp))
            s2 = discretizar(estado, entorno.nombres, tabla)
            actualizar(Q, s, a, r, s2, terminado, hp["alfa"], hp["gamma"])
            s = s2
            ahorro += r

        ahorros.append(ahorro)
        if (episodio + 1) % 40 == 0:
            media = np.mean(ahorros[-40:])
            print(f"episodio {episodio + 1:4d}  epsilon {epsilon:.2f}  ahorro medio {media:6.2f} $")

    return Q, acciones, ahorros

def evaluar(cfg, Q, acciones, tabla, hp=None, bloques=None):
    """Examen: juega los bloques de test (o los indicados) con epsilon = 0 y apunta la factura.
    Devuelve una lista con un diccionario por bloque."""
    hp = hp or {"n_acciones": len(acciones)}
    rng = np.random.default_rng(0)            # con epsilon = 0 no se usa, pero elegir_accion lo pide
    filas = []
    for bloque in bloques if bloques is not None else cfg["bloques_test"]:
        entorno = crear_entorno(cfg, bloque, info=hp.get("info"))  # recompensa "coste": la factura real

        def politica(estado):
            s = discretizar(estado, entorno.nombres, tabla)
            a = elegir_accion(Q, s, 0, rng)
            return valor_accion(a, acciones, estado, entorno.nombres, hp)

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