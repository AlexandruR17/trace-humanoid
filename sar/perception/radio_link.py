"""Legătura radio robot – centrul de comandă: cât de bine trece semnalul prin plăci și când merge prin dronă.

Model obișnuit de propagare la 868 MHz (Wi-Fi HaLow: mai lent decât cel de 2,4 GHz, dar trece mai bine prin beton): pierderea crește cu distanța, iar fiecare placă sau perete de beton mai ia câțiva decibeli.
Drumul robot – dronă – centru are două bucăți, fiecare cu pierderea ei; contează cea mai slabă. Din puterea primită ies partea de
pachete pierdute, cât de des trece o imagine și întârzierea comenzilor.
"""
from __future__ import annotations

import math

import numpy as np

POWER = 20.0  # [dBm] emisia, cu tot cu antene
LOSS_1M, EXPONENT = 31.0, 2.2  # [dB] la 1 m; cât de repede scade cu distanța
WALL, SLAB = 7.0, 0.9  # [dB] o placă de beton armat; [m] ce e mai mic de atât e moloz și semnalul îl ocolește
FADING, MEMORY = 2.5, 0.85  # [dB] cât variază semnalul; cât ține minte valoarea dinainte
HALF_LOST, SLOPE = -88.0, 2.5  # [dBm] aici se pierde jumătate din pachete; cât de brusc
BETTER = 4.0  # [dB] cu cât trebuie să fie mai bun celălalt drum ca să îl schimbe
WEAK = -78.0  # [dBm]
ORDER_LIMIT = 1.0  # [s] cel mult atât întârzie o comandă: se retrimite și pe canalul îngust, care trece mereu


def received(distance: float, walls: float) -> float:
    """Puterea primită [dBm]."""
    return POWER - LOSS_1M - 10 * EXPONENT * math.log10(max(distance, 1.0)) - WALL * walls


def lost(dbm: float) -> float:
    """Partea de pachete pierdute, 0…1."""
    return 1.0 / (1.0 + math.exp((dbm - HALF_LOST) / SLOPE))


class RadioLink:
    def __init__(self, base, seed: int = 0):
        """`base`: antena centrului de comandă, în curte (x, y, z)."""
        self.base, self.rng = np.asarray(base, float), np.random.default_rng(seed)
        self.fade = np.zeros(2)
        self.direct, self.relay, self.via = received(1, 0), None, "direct"
        self.dbm, self.worst = self.direct, 0.0
        self.sent = self.passed = 0
        self.news: list[str] = []
        self.late = 0.0  # [s] de când așteaptă comanda de acum
        self.age = 0.0  # [s] de când nu a mai trecut o imagine

    def step(self, dt: float, robot, drone, walls):
        """`walls(a, b)`: câte plăci sunt între două puncte; `drone`: poziția ei, sau None dacă nu e releu."""
        def leg(a, b):
            return received(float(np.linalg.norm(np.subtract(a, b))), walls(a, b))

        self.fade = MEMORY * self.fade + math.sqrt(1 - MEMORY**2) * self.rng.normal(0, FADING, 2)
        self.direct = leg(robot, self.base) + self.fade[0]
        self.relay = None if drone is None else min(leg(robot, drone) + self.fade[1], leg(drone, self.base))
        was = self.via
        if self.relay is None:
            self.via = "direct"
        elif was == "direct" and self.relay > self.direct + BETTER:
            self.via = "drona"
        elif was == "drona" and self.direct > self.relay + BETTER:
            self.via = "direct"
        self.dbm = self.direct if self.via == "direct" else self.relay
        self.worst = min(self.worst, self.dbm)
        self.age += dt
        if self.via == "drona" and was == "direct":
            self.news.append(f"semnalul radio direct scade sub plăci ({self.direct:.0f} dBm): trec prin dronă ({self.relay:.0f} dBm)")

    @property
    def loss(self) -> float:
        return lost(self.dbm)

    def frame(self) -> bool:
        """Trece imaginea trimisă acum? E împărțită în pachete; câteva pierdute se retrimit, mai multe o strică."""
        self.sent += 1
        ok = bool(self.rng.random() < (1 - self.loss) ** 3)
        if ok:
            self.passed, self.age = self.passed + 1, 0.0
        return ok

    def order(self, dt: float) -> bool:
        """O comandă încearcă să treacă; dacă nu, se retrimite la pasul următor, deci doar întârzie, cel mult `ORDER_LIMIT`."""
        self.late += dt
        if self.late < ORDER_LIMIT and self.rng.random() < self.loss:
            return False
        self.late = 0.0
        return True

    def state(self) -> dict:
        return {"dbm": self.dbm, "direct": self.direct, "releu": self.relay, "prin": self.via, "pierdute": self.loss * 100,
                "nivel": 0 if self.dbm > WEAK else 1 if self.loss < 0.5 else 2, "vechime": self.age}
