"""Detectorul de pericole de pe robot: gaz metan, monoxid de carbon și radiații.

Valorile din clădire sunt inventate (un model simplu: nivelul fiecărei încăperi plus o sursă locală). Detectorul se poartă ca unul
real: răspunde cu întârziere și are zgomot. Pragurile sunt valori uzuale de lucru:
  metan      10 % LIE atenție, 20 % LIE pericol (LIE = limita inferioară de explozie);
  CO         20 ppm limita de expunere pe 8 ore, 100 ppm pe termen scurt (Directiva UE 2017/164);
  radiații   1 µSv/h peste fondul natural, 100 µSv/h perimetrul interior la o urgență (AIEA).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sar.mechatronics.gas_chain import GasChain

LEVELS = ("normal", "atenție", "pericol")


@dataclass(frozen=True)
class Hazard:
    key: str
    name: str
    unit: str
    warn: float
    danger: float
    tau: float  # [s] constanta de timp a senzorului
    noise: float  # zgomot relativ
    floor: float  # [unitatea] zgomot minim și capătul scării
    log: bool = False  # scară logaritmică

    def fill(self, v: float) -> float:
        """Cât se umple bara: 0…0.5 până la atenție, 0.5…0.85 până la pericol, apoi până la 1."""
        if self.log:
            f = lambda q: math.log10(max(q, self.floor) / self.floor)  # noqa: E731
        else:
            f = float
        a, b, x = f(self.warn), f(self.danger), f(max(v, 0.0))
        if x < a:
            return 0.5 * x / a
        return 0.5 + 0.35 * (x - a) / (b - a) if x < b else min(1.0, 0.85 + 0.15 * (x - b) / (b - a))

    def level(self, v: float) -> int:
        return 0 if v < self.warn else 1 if v < self.danger else 2

    def text(self, v: float) -> str:
        return f"{v:.{1 if self.log else 0}f}".replace(".", ",") + f" {self.unit}"


GAS = Hazard("gaz", "Gaz metan", "% LIE", 10.0, 20.0, 4.0, 0.03, 0.3)
CO = Hazard("co", "Monoxid de carbon", "ppm", 20.0, 100.0, 6.0, 0.03, 0.5)
RAD = Hazard("rad", "Radiații", "µSv/h", 1.0, 100.0, 3.0, 0.06, 0.1, True)
HAZARDS = (GAS, CO, RAD)
SETTLE = 15.0  # [s] după atât senzorii s-au obișnuit cu încăperea nouă

# nivelul de fond al fiecărei încăperi: (gaz, CO, radiații)
ROOMS = {"curtea": (0.0, 2.0, 0.11), "gol jos": (3.0, 7.0, 0.12), "fisura": (1.0, 4.0, 0.11), "gol foarte jos": (7.0, 13.0, 0.13),
         "camera 1": (18.0, 16.0, 0.14), "camera 2": (5.0, 46.0, 0.15)}


class HazardField:
    """Ce e în aer și cât radiază, în fiecare punct al clădirii."""

    def __init__(self, cfg):
        gap = (cfg.room_x[1] + cfg.room2_x[0]) / 2
        self.edges = (cfg.crouch_x[0], cfg.crouch_x[1], cfg.crawl_x[0], cfg.crawl_x[1], gap)
        self.leak = np.array([cfg.room_x[1] - 1.0, cfg.room_half_width - 0.3])  # țeavă de gaz ruptă, în prima cameră
        self.smoulder = np.array([cfg.room2_x[1] - 0.5, 0.4])  # cablu care mocnește, în a doua cameră
        self.source = np.array([cfg.room2_x[1] - 0.6, cfg.room_half_width - 0.5])  # sursă radioactivă, în a doua cameră

    def room(self, x: float) -> str:
        return tuple(ROOMS)[sum(x >= e for e in self.edges)]

    def at(self, x: float, y: float) -> np.ndarray:
        name, p = self.room(x), np.array([x, y])
        gas, co, rad = ROOMS[name]
        if name == "camera 1":
            gas += 22.0 * math.exp(-np.linalg.norm(p - self.leak) / 2.0)
        if name == "camera 2":
            co += 40.0 * math.exp(-np.linalg.norm(p - self.smoulder) / 1.5)
        wall = 1.0 if name == "camera 2" else 0.4
        rad += wall * 30.0 / max(float(np.sum((p - self.source) ** 2)), 0.1)  # scade cu pătratul distanței
        return np.array([gas, co, rad])


class Detector:
    """Senzorii de pe robot, cu jurnalul valorilor pentru raport."""

    def __init__(self, field: HazardField, seed: int = 0):
        self.gas = GasChain(seed)  # metanul trece prin tot lanțul de măsură al senzorului
        self.field, self.rng = field, np.random.default_rng(seed)
        self.state = None
        self.value = np.zeros(3)
        self.t = 0.0
        self.rows: list[tuple[float, ...]] = []  # timpul, x și cele trei valori
        self.worst = [0, 0, 0]  # nivelul maxim anunțat

    def step(self, x: float, y: float, dt: float) -> list[tuple[Hazard, int, float]]:
        """O măsurătoare; întoarce pericolele care tocmai au trecut, pentru prima dată, într-un nivel mai mare."""
        true = self.field.at(x, y)
        tau = np.array([h.tau for h in HAZARDS])
        self.state = true if self.state is None else self.state + (true - self.state) * (1 - np.exp(-dt / tau))
        sd = np.array([max(h.noise * s, 0.1 * h.floor) for h, s in zip(HAZARDS, self.state)])
        self.value = np.maximum(self.state + self.rng.normal(0, sd), 0.0)
        self.value[0] = self.gas.step(float(self.state[0]), dt)
        self.t += dt
        self.rows.append((self.t, x, *self.value))
        new = []
        for i, h in enumerate(HAZARDS):
            level = h.level(float(self.state[i]))
            if level > self.worst[i]:
                self.worst[i] = level
                new.append((h, level, float(self.state[i])))
        return new

    def between(self, x0: float, x1: float) -> dict[str, float] | None:
        """Nivelul ridicat măsurat într-o zonă. Primele secunde se lasă deoparte: senzorul arată încă aerul din zona dinainte."""
        a = np.array(self.rows).reshape(-1, 5)
        a = a[(a[:, 1] >= x0 - 0.05) & (a[:, 1] <= x1 + 0.05)]
        if not len(a):
            return None
        settled = a[a[:, 0] >= a[0, 0] + SETTLE]
        a = settled if len(settled) else a[-max(len(a) // 3, 1):]  # zonă scurtă: doar capătul ei
        return {h.key: float(np.percentile(a[:, i + 2], 95)) for i, h in enumerate(HAZARDS)}
