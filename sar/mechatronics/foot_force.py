"""Tălpi cu senzori de forță: câte patru celule pe talpă, centrul de presiune și detectarea alunecării.

Simularea dă forța totală pe talpă și cuplurile din gleznă. Din echilibrul tălpii, centrul de presiune (CoP) este
    x = τ_tangaj / Fz,   y = −τ_ruliu / Fz
iar forța se împarte între cele patru colțuri după poziția lui. Celulele au zgomot și pas de citire; din ele robotul
recalculează CoP, cum ar face pe un robot real.
"""
from __future__ import annotations

import numpy as np

X0, X1, HALF = -0.05, 0.12, 0.03  # [m] călcâiul, vârful și jumătatea lățimii tălpii, față de gleznă
NOISE, STEP = 1.5, 0.5  # [N] zgomotul unei celule și pasul convertorului
LOADED = 85.0  # [N] sub atât talpa nu poartă greutatea (un sfert din robot)
SLIP_SPEED, SLIP_TIME = 0.30, 0.10  # [m/s], [s] talpa încărcată care se mișcă atât alunecă
CELLS = ("călcâi stânga", "călcâi dreapta", "vârf stânga", "vârf dreapta")


class Foot:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.cells, self.cop = np.zeros(4), None  # [N]; (x, y) [m] sau None în aer
        self.grip, self.moving, self.slipping = 0.0, 0.0, False

    def step(self, force, pitch_torque: float, roll_torque: float, speed: float, dt: float) -> bool:
        """O citire. `force` în lume [N], `speed` = viteza orizontală a tălpii. Întoarce True când începe o alunecare."""
        fz = max(float(force[2]), 0.0)
        u = v = 0.5
        if fz > 10:
            u = np.clip((pitch_torque / fz - X0) / (X1 - X0), 0, 1)
            v = np.clip((-roll_torque / fz + HALF) / (2 * HALF), 0, 1)
        share = np.array([(1 - u) * v, (1 - u) * (1 - v), u * v, u * (1 - v)])
        self.cells = np.maximum(np.round((fz * share + self.rng.normal(0, NOISE, 4)) / STEP) * STEP, 0.0)
        total = self.cells.sum()
        self.cop = None
        if total > 30:
            self.cop = (X0 + (X1 - X0) * self.cells[2:].sum() / total, HALF * (self.cells[[0, 2]].sum() - self.cells[[1, 3]].sum()) / total)
        self.grip = float(np.hypot(force[0], force[1]) / fz) if fz > LOADED else 0.0  # cât din frecare folosește
        self.moving = self.moving + dt if fz > LOADED and speed > SLIP_SPEED else 0.0
        was, self.slipping = self.slipping, self.moving >= SLIP_TIME
        return self.slipping and not was

    @property
    def load(self) -> float:
        return float(self.cells.sum())
