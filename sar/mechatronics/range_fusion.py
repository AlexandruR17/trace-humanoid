"""Distanța din față: camera de adâncime și un senzor cu ultrasunete, combinate după încrederea în fiecare.

Camera e precisă, dar lumina nu trece prin praf; ultrasunetele trec, dar sunt mai puțin exacte. Ponderea fiecăruia este
1/σ². Ultrasunetele măsoară timpul ecoului; viteza sunetului se corectează cu temperatura: c = 331.3 + 0.606·T.
"""
from __future__ import annotations

import math

import numpy as np

US_MAX, US_NOISE = 4.0, 0.012  # [m]
CAM_MAX, CAM_NOISE, PIXELS = 8.0, 0.0038, 60  # [m], [1/m], pixelii din mijlocul imaginii
BLIND = 0.25  # sub atâția pixeli valizi, camera nu mai e folosită
CLEAR_AIR = 0.12  # [1/m] atenuarea prin praful obișnuit


class RangeFusion:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.echo_us = self.ultrasonic = self.camera = self.fused = None
        self.valid, self.weight = 1.0, 1.0  # pixeli valizi; cât contează camera, 0…1

    def step(self, true: float, temperature: float, extinction: float = CLEAR_AIR) -> float | None:
        """`true`: distanța până la primul obiect din conul senzorilor [m]; `extinction`: cât de des e praful [1/m]."""
        c = 331.3 + 0.606 * temperature
        self.ultrasonic = self.echo_us = None
        if true < US_MAX:
            self.echo_us = round(2 * (true + self.rng.normal(0, US_NOISE)) / c * 1e6)
            self.ultrasonic = self.echo_us * 1e-6 * c / 2
        # doar praful în plus față de aerul obișnuit ascunde pixeli
        p = math.exp(-2 * max(extinction - CLEAR_AIR, 0.0) * min(true, CAM_MAX))
        self.valid = float(self.rng.binomial(PIXELS, p)) / PIXELS
        self.camera = None
        sigma = CAM_NOISE * true**2 / math.sqrt(max(self.valid, 1 / PIXELS)) + 0.002
        if self.valid >= BLIND and true < CAM_MAX:
            self.camera = true + self.rng.normal(0, sigma)
        wc = 0.0 if self.camera is None else 1 / sigma**2
        wu = 0.0 if self.ultrasonic is None else 1 / US_NOISE**2
        self.weight = wc / (wc + wu) if wc + wu else 0.0
        self.fused = (wc * (self.camera or 0) + wu * (self.ultrasonic or 0)) / (wc + wu) if wc + wu else None
        return self.fused

    @property
    def blind(self) -> bool:
        return self.valid < BLIND
