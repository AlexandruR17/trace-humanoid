"""Lanțul de măsură al senzorului de gaz MQ-4, de la aer la procente din limita de explozie.

    gaz → rezistența senzorului → divizor de tensiune → filtru RC → convertor analog-digital → mediere → calibrare → % LIE

Rs/R0 = A · ppm^(−B) (panta din foaia de catalog a MQ-4), V = Vcc · RL / (RL + Rs), apoi un divizor la 3.3 V.
R0 diferă de la senzor la senzor, deci fără calibrare valoarea e greșită; calibrarea folosește un gaz etalon de 5000 ppm.
"""
from __future__ import annotations

import math

import numpy as np

A, B = 12.0, 0.36
VCC, VREF, BITS = 5.0, 3.3, 12
RL = 20_000.0  # [Ω] rezistența de sarcină
R0_BOOK = 10_000.0  # [Ω] valoarea din catalog
SCALE = VREF / VCC  # divizorul care aduce 5 V la 3.3 V
TAU = 0.5  # [s] filtrul trece-jos: 100 kΩ · 4.7 µF
LIE = 500.0  # [ppm] pentru 1 % LIE metan (LIE = 5 % din volum)
AVERAGE = 16  # [citiri]
CLEAN = 16.0  # [ppm] sub atât senzorul nu mai vede diferența


class GasChain:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.r0 = R0_BOOK * self.rng.choice([0.86, 1.16])  # senzorul acesta, față de catalog
        self.r0_cal = self._r0_from(5000.0, self._code(5000.0))
        self.v = None
        self.ppm = self.rs = self.v_sensor = self.v_adc = self.lie = self.lie_raw = 0.0
        self.code = 0

    def _rs(self, ppm: float) -> float:
        return self.r0 * A * max(ppm, CLEAN) ** -B

    def _volts(self, ppm: float) -> float:
        return VCC * RL / (RL + self._rs(ppm))

    def _code(self, ppm: float) -> float:
        """Media a 16 citiri la calibrare."""
        return float(np.mean(np.round((self._volts(ppm) * SCALE + self.rng.normal(0, 0.004, AVERAGE)) / VREF * (2**BITS - 1))))

    @staticmethod
    def _rs_from(code: float) -> float:
        v = max(code, 1.0) / (2**BITS - 1) * VREF / SCALE
        return RL * (VCC - v) / v

    def _r0_from(self, ppm: float, code: float) -> float:
        return self._rs_from(code) / (A * ppm**-B)

    def step(self, percent_lie: float, dt: float) -> float:
        """Din concentrația reală [% LIE], ce afișează aparatul [% LIE]."""
        self.ppm = max(percent_lie * LIE, 0.0)
        self.rs, self.v_sensor = self._rs(self.ppm), self._volts(self.ppm)
        x = self.v_sensor * SCALE
        self.v = x if self.v is None else self.v + (x - self.v) * (1 - math.exp(-dt / TAU))
        self.v_adc = self.v
        self.code = int(np.clip(np.mean(np.round((self.v + self.rng.normal(0, 0.004, AVERAGE)) / VREF * (2**BITS - 1))), 1, 2**BITS - 1))
        rs = self._rs_from(self.code)
        low = CLEAN / LIE
        self.lie = max((rs / self.r0_cal / A) ** (-1 / B) / LIE - low, 0.0)
        self.lie_raw = max((rs / R0_BOOK / A) ** (-1 / B) / LIE - low, 0.0)
        return self.lie
