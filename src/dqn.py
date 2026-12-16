"""DQN y Double DQN para gestionar la batería (programado con PyTorch, sin librerías de RL).

Es el mismo Q-learning, pero la tabla Q se sustituye por una red neuronal que recibe las
variables del estado escaladas (sin discretizar) y calcula el valor de cada acción. Para que
aprenda de forma estable se usan los dos trucos del DQN:
  - memoria de experiencias: se aprende de lotes de experiencias pasadas sacadas al azar;
  - red objetivo: una copia de la red, que se actualiza cada cierto tiempo, calcula el objetivo.
Con doble=True el objetivo es el de Double DQN: la red principal elige la acción y la red
objetivo la valora.
Con accion_autoconsumo=True se añade una acción más, "hacer autoconsumo" (guardar justo el sol
que sobra y, si el precio supera un umbral, cubrir justo lo que gasta la casa): el agente híbrido
aprende cuándo seguir esa regla y cuándo usar las acciones fijas.
"""
import copy

import numpy as np
import torch
from torch import nn

from src.entorno import crear_entorno
from src.baselines import autoconsumo
from src.evaluar import ejecutar_politica
from src.qlearning import crear_acciones


# --- Pieza 1: escalar el estado ------------------------------------------------------------

class Escalador:
    """Resta la media y divide por la desviación de cada variable, para que todas tengan una
    escala parecida (si no, la radiación, que llega a 1000, taparía al precio, que vale 0,15).
    La media y la desviación se calculan SOLO con los bloques de entrenamiento."""

    def __init__(self, media, desviacion):
        self.media = media.astype(np.float32)
        self.desviacion = np.maximum(desviacion, 1e-3).astype(np.float32)

    def __call__(self, estado):
        return (np.asarray(estado, dtype=np.float32) - self.media) / self.desviacion

    @staticmethod
    def desde_entrenamiento(entornos, semilla=0):
        """Juega un episodio con acciones al azar en cada bloque de entrenamiento (así la
        batería toma valores variados) y mide la media y la desviación de cada variable."""
        rng = np.random.default_rng(semilla)
        estados = []
        for entorno in entornos.values():
            estado, _ = entorno.reset()
            terminado = False
            while not terminado:
                estados.append(estado)
                estado, _, terminado, _, _ = entorno.step(rng.uniform(-1, 1))
        estados = np.array(estados)
        return Escalador(estados.mean(axis=0), estados.std(axis=0))


# --- Acciones: las N fijas y, si se pide, la de autoconsumo --------------------------------

def valor_accion(a, acciones, estado, nombres, hp):
    """Convierte la posición elegida por la red en la acción para CityLearn."""
    if a < len(acciones):
        return acciones[a]
    return autoconsumo(estado, nombres, hp["umbral_autoconsumo"])     # la acción extra


def n_salidas(hp):
    return hp["n_acciones"] + (1 if hp.get("accion_autoconsumo", False) else 0)


# --- Pieza 2: la red neuronal --------------------------------------------------------------

def crear_red(n_estado, n_acciones, neuronas=64):
    """Red de dos capas ocultas: estado (n_estado números) -> valor de cada acción."""
    return nn.Sequential(
        nn.Linear(n_estado, neuronas), nn.ReLU(),
        nn.Linear(neuronas, neuronas), nn.ReLU(),
        nn.Linear(neuronas, n_acciones),
    )


def elegir_accion(red, estado_escalado, epsilon, rng):
    """ε-greedy, igual que en el Q-learning, pero el valor de cada acción lo calcula la red."""
    if rng.random() < epsilon:
        return int(rng.integers(red[-1].out_features))           # explorar
    with torch.no_grad():
        valores = red(torch.as_tensor(estado_escalado).unsqueeze(0))
    return int(valores.argmax())                                  # aprovechar


# --- Pieza 3: la memoria de experiencias ---------------------------------------------------

class Memoria:
    """Guarda las últimas `capacidad` experiencias (s, a, r, s2, terminado) y devuelve lotes al azar."""

    def __init__(self, capacidad, n_estado):
        self.s = np.zeros((capacidad, n_estado), dtype=np.float32)
        self.a = np.zeros(capacidad, dtype=np.int64)
        self.r = np.zeros(capacidad, dtype=np.float32)
        self.s2 = np.zeros((capacidad, n_estado), dtype=np.float32)
        self.terminado = np.zeros(capacidad, dtype=np.float32)
        self.capacidad, self.posicion, self.llena = capacidad, 0, False

    def guardar(self, s, a, r, s2, terminado):
        i = self.posicion
        self.s[i], self.a[i], self.r[i], self.s2[i], self.terminado[i] = s, a, r, s2, terminado
        self.posicion = (i + 1) % self.capacidad                  # al llenarse, se pisa lo más viejo
        self.llena = self.llena or self.posicion == 0

    def __len__(self):
        return self.capacidad if self.llena else self.posicion

    def lote(self, tamano, rng):
        i = rng.integers(len(self), size=tamano)
        return (torch.as_tensor(self.s[i]), torch.as_tensor(self.a[i]), torch.as_tensor(self.r[i]),
                torch.as_tensor(self.s2[i]), torch.as_tensor(self.terminado[i]))


# --- Pieza 4: el paso de aprendizaje -------------------------------------------------------

def paso_aprendizaje(red, red_objetivo, optimizador, lote, gamma, doble):
    """Acerca Q_red(s, a) al objetivo r + γ·Q(s2, mejor acción) en un lote de experiencias."""
    s, a, r, s2, terminado = lote
    with torch.no_grad():
        if doble:
            # Double DQN: la red principal ELIGE la mejor acción y la red objetivo la VALORA
            mejor = red(s2).argmax(dim=1, keepdim=True)
            valor_s2 = red_objetivo(s2).gather(1, mejor).squeeze(1)
        else:
            # DQN: la red objetivo elige y valora (coge el máximo)
            valor_s2 = red_objetivo(s2).max(dim=1).values
        objetivo = r + gamma * valor_s2 * (1 - terminado)        # sin futuro en la última hora
    q = red(s).gather(1, a.unsqueeze(1)).squeeze(1)              # Q_red(s, a) de cada experiencia
    error = nn.functional.smooth_l1_loss(q, objetivo)            # como (objetivo - q)², pero robusto
    optimizador.zero_grad()
    error.backward()                                              # calcula hacia dónde girar cada peso
    nn.utils.clip_grad_norm_(red.parameters(), 10.0)
    optimizador.step()                                            # gira los pesos un poco
    return float(error)


# --- Pieza 5: entrenar ---------------------------------------------------------------------

def entrenar(cfg, hp, semilla):
    """Entrena la red en los bloques de entrenamiento.
    Devuelve la red, las acciones, el escalador y el ahorro ($) de cada episodio."""
    rng = np.random.default_rng(semilla)
    torch.manual_seed(semilla)
    acciones = crear_acciones(hp["n_acciones"])
    bloques = cfg["bloques_entrenamiento"]
    entornos = {b: crear_entorno(cfg, b, info=hp["info"], recompensa=hp["recompensa"]) for b in bloques}
    escalador = Escalador.desde_entrenamiento(entornos)
    n_estado = next(iter(entornos.values())).n_estado

    red = crear_red(n_estado, n_salidas(hp), hp["neuronas"])
    red_objetivo = copy.deepcopy(red)
    optimizador = torch.optim.Adam(red.parameters(), lr=hp["tasa_aprendizaje"])
    memoria = Memoria(hp["memoria"], n_estado)
    pasos, ahorros = 0, []

    for episodio in range(hp["episodios"]):
        progreso = episodio / (hp["fraccion_exploracion"] * hp["episodios"])
        epsilon = max(hp["eps_fin"], hp["eps_inicio"] - progreso * (hp["eps_inicio"] - hp["eps_fin"]))

        entorno = entornos[bloques[episodio % len(bloques)]]
        estado, _ = entorno.reset()
        s = escalador(estado)
        terminado = False
        ahorro = 0.0

        while not terminado:
            a = elegir_accion(red, s, epsilon, rng)
            estado, r, terminado, _, _ = entorno.step(valor_accion(a, acciones, estado, entorno.nombres, hp))
            s2 = escalador(estado)
            memoria.guardar(s, a, r, s2, terminado)
            s = s2
            ahorro += r
            pasos += 1
            if len(memoria) >= hp["inicio_aprendizaje"]:
                paso_aprendizaje(red, red_objetivo, optimizador, memoria.lote(hp["lote"], rng), hp["gamma"], hp["doble"])
            if pasos % hp["actualizar_objetivo"] == 0:
                red_objetivo.load_state_dict(red.state_dict())   # la diana se mueve solo de vez en cuando

        ahorros.append(ahorro)
        if (episodio + 1) % 20 == 0:
            media = np.mean(ahorros[-20:])
            print(f"episodio {episodio + 1:4d}  epsilon {epsilon:.2f}  ahorro medio {media:6.2f} $", flush=True)

    return red, acciones, escalador, ahorros


# --- Pieza 6: evaluar ----------------------------------------------------------------------

def evaluar(cfg, red, acciones, escalador, hp, bloques=None):
    """Examen: juega los bloques de test (o los indicados) con ε = 0 y apunta la factura real."""
    rng = np.random.default_rng(0)
    filas = []
    for bloque in bloques if bloques is not None else cfg["bloques_test"]:
        entorno = crear_entorno(cfg, bloque, info=hp["info"])    # recompensa "coste": la factura real

        def politica(estado):
            a = elegir_accion(red, escalador(estado), 0.0, rng)
            return valor_accion(a, acciones, estado, entorno.nombres, hp)

        resultado = ejecutar_politica(entorno, politica)
        filas.append({"bloque": bloque, "coste": resultado["coste"]})
        print(f"  bloque {bloque:2d}: factura {resultado['coste']:.2f} $", flush=True)
    return filas


if __name__ == "__main__":
    from src.entorno import cargar_config
    torch.set_num_threads(1)
    cfg = cargar_config("configs/base.yaml")
    hp = cargar_config("configs/dqn.yaml")
    hp["episodios"] = 40
    red, acciones, escalador, ahorros = entrenar(cfg, hp, semilla=0)
    evaluar(cfg, red, acciones, escalador, hp)
