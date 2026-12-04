
import numpy as np

def discretizar(estado, nombres):
    """Convierte el estado (33 números) en 3 enteros: (hora, casilla_soc, casilla_precio)."""
    # Hora: CityLearn da 1..24, el % 24 lo convierte en 0..23 (te lo doy hecho como ejemplo)
    hora = int(estado[nombres.index("hour")]) % 24

    # Batería: valor entre 0 y 1 -> cajita 0, 1, 2, 3 o 4
    soc = estado[nombres.index("electrical_storage_soc")]
    casilla_soc = min(int(soc * 5 ), 4)

    # Precio: percentil entre 0 y 1 -> cajita 0, 1, 2 o 3
    percentil = estado[nombres.index("percentil_24h")]
    casilla_precio = min(int(percentil * 4), 3)

    return (hora, casilla_soc, casilla_precio)

def crear_acciones(n):
    """Devuelve n acciones repartidas por igual entre -1 (descargar a tope) y 1 (cargar a tope).
    n tiene que ser impar para que exista la acción 0 (no hacer nada)."""
    if n % 2 == 0:
        raise ValueError(f"n tiene que ser impar (para que exista el 0), y has puesto {n}")
    return np.linspace(-1, 1, n)

def crear_tabla_q(n_acciones):
    """Tabla Q llena de ceros: una fila por situación (24 x 5 x 4) y una columna por acción."""
    return np.zeros((24, 5, 4, n_acciones))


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

if __name__ == "__main__":
    # Prueba: repetimos el ejemplo de los números
    Q = crear_tabla_q(5)
    s, s2 = (14, 4, 0), (15, 4, 0)
    Q[s2] = [0, 0, 0, 0, 2]          # desde s2, lo mejor vale 2
    a, r = 4, -0.5
    actualizar(Q, s, a, r, s2, False, alfa=0.1, gamma=0.99)
    print("tras 1 vez:", round(Q[s][a], 3))
    for _ in range(49):
        actualizar(Q, s, a, r, s2, False, alfa=0.1, gamma=0.99)
    print("tras 50 veces:", round(Q[s][a], 3))
    Q2 = crear_tabla_q(5)
    for _ in range(50):
        actualizar(Q2, s, a, r, s2, True, alfa=0.1, gamma=0.99)
    print("si es la ultima hora:", round(Q2[s][a], 3))