"""Políticas sencillas de referencia (baselines).

Cada política es una función f(estado, nombres, rng) -> acción en [-1, 1]
  - estado:  vector de NumPy que devuelve EntornoBateria
  - nombres: lista con el nombre de cada posición del estado
  - rng:     generador aleatorio de NumPy (solo lo usa la aleatoria)
Acción positiva = cargar la batería; negativa = descargar; 0 = no tocarla.
"""


def sin_bateria(estado, nombres, rng):
    """Nunca usa la batería. Es la referencia: ahorro 0 %."""
    return 0.0


def aleatoria(estado, nombres, rng):
    """Carga y descarga al azar."""
    return float(rng.uniform(-1, 1))


def regla_hora(estado, nombres, rng):
    """Carga a mediodía (sol) y descarga por la tarde-noche."""
    hora = estado[nombres.index("hour")]
    if 10 <= hora <= 14:
        return 0.25
    if 16 <= hora <= 20:
        return -0.3
    return 0.0


def regla_precio(estado, nombres, rng):
    """Carga si la luz está barata y descarga si está cara (umbrales fijos)."""
    precio = estado[nombres.index("electricity_pricing")]
    if precio < 0.13:
        return 0.3
    if precio > 0.20:
        return -0.3
    return 0.0


def regla_percentil_24h(estado, nombres, rng):
    """Usa los precios del mercado diario: carga si esta hora está entre el 25 %
    más barato de las próximas 24 h y descarga si está entre el 25 % más caro.
    Solo funciona con info = "24h"."""
    percentil = estado[nombres.index("percentil_24h")]
    if percentil < 0.25:
        return 0.5
    if percentil > 0.75:
        return -0.5
    return 0.0


# Políticas que solo usan la hora y el precio actuales (funcionan con cualquier nivel de info)
BASELINES_SIN_FUTURO = {
    "sin_bateria": sin_bateria,
    "aleatoria": aleatoria,
    "regla_hora": regla_hora,
    "regla_precio": regla_precio,
}
# Políticas que necesitan el resumen de las próximas 24 h (info = "24h")
BASELINES_24H = {"regla_percentil_24h": regla_percentil_24h}
