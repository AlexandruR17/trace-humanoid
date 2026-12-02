"""Parametri globali ai robotului și ai modurilor de locomoție.

Valorile marcate (EST) sunt estimări inițiale. În săptămâna 3 le înlocuim cu
valorile măsurate din simulare (cost of transport, viteze reale ale politicii RL).
"""
from dataclasses import dataclass
from enum import IntEnum

G = 9.81
ROBOT_MASS = 35.0          # kg, Unitree G1 (EST)
ROBOT_HEIGHT = 1.32        # m, Unitree G1 în picioare
ROBOT_RADIUS = 0.30        # m, amprenta folosită la "umflarea" obstacolelor
BASE_POWER_W = 60.0        # W, calculator de bord + senzori (EST)


class Mode(IntEnum):
    """Moduri de deplasare, ordonate de la cel mai puțin la cel mai restrictiv."""
    WALK = 0
    CROUCH = 1
    CRAWL = 2
    BLOCKED = 3


@dataclass(frozen=True)
class ModeSpec:
    name: str
    min_clearance: float   # m, spațiu liber vertical minim (sol -> tavan)
    base_height: float     # m, comanda de înălțime a bazinului pentru politica RL
    max_speed: float       # m/s (EST)
    cost_of_transport: float  # adimensional, E / (m g d) (EST)
    max_step: float        # m, treapta maximă urcată în acest mod
    switch_time: float     # s, timpul de tranziție spre acest mod


MODES = {
    Mode.WALK:   ModeSpec("mers",    1.45, 0.74, 0.60, 1.5, 0.25, 1.5),
    Mode.CROUCH: ModeSpec("ghemuit", 1.00, 0.52, 0.35, 2.3, 0.15, 1.5),
    Mode.CRAWL:  ModeSpec("tarare",  0.55, 0.28, 0.15, 3.8, 0.12, 4.0),
}

MOVABLE_MODES = (Mode.WALK, Mode.CROUCH, Mode.CRAWL)
