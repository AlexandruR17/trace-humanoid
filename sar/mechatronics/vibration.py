"""Accelerometrul lăsat pe placă: avertizare înainte de zguduitura puternică și rigiditatea clădirii.

Avertizarea e cea folosită în seismologie, STA/LTA: energia medie din ultimele 0.25 s împărțită la cea din ultimele secunde.
Unda P, slabă, ajunge înaintea undei S, care zguduie; raportul sare când sosește prima.

Clădirea vibrează mereu puțin, cel mai tare la frecvența ei proprie. Dacă aceasta scade după o replică, structura a pierdut
din rigiditate (f ~ √k). Semnalul e simulat; frecvența e măsurată din el cu transformata Fourier.
"""
from __future__ import annotations

import math

import numpy as np

FS = 200  # [Hz]
NATURAL, LOSS, DAMPING = 6.8, 0.06, 0.015  # [Hz] frecvența proprie; cât scade după replică; amortizarea
AMBIENT, SENSOR = 1.5, 0.3  # [mg] vibrația obișnuită a plăcii și zgomotul senzorului
LEAD = 1.2  # [s] cu cât ajunge unda P înaintea undei S (replică la ~10 km)
P_WAVE, S_WAVE = 18.0, 160.0  # [mg]
STA, LTA, TRIGGER = 0.25, 15.0, 10.0  # [s], [s], raportul care declanșează alarma
WINDOW, NEED = 30.0, 14.0  # [s] cât semnal folosește pentru frecvență și de la cât începe


class SlabMonitor:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.data: list[float] = []
        self.f, self.y = NATURAL, [0.0, 0.0]
        self.short = self.long = None
        self.alarm_at, self.ratio, self.t = None, 1.0, 0.0
        self.hit = False  # a trecut printr-o replică
        self.before = self.after = None  # [Hz] frecvența proprie înainte și după replică

    def _shake(self, n: int, s_wave: float, p_wave: bool) -> np.ndarray:
        out = np.zeros(n)
        w = 2 * math.pi * self.f / FS
        r = math.exp(-DAMPING * w)
        c, q = r * math.cos(w), r * r  # zgomotul care dă exact AMBIENT la ieșire
        gain = AMBIENT * math.sqrt((1 - q) * ((1 + q) ** 2 - 4 * c * c) / (1 + q))
        for i in range(n):  # placa: un oscilator slab amortizat, împins de zgomot
            y = 2 * c * self.y[0] - q * self.y[1] + gain * self.rng.normal()
            self.y = [y, self.y[0]]
            out[i] = y
        k = self.t + np.arange(n) / FS
        if p_wave:
            out += P_WAVE * np.sin(2 * math.pi * 9 * k) * self.rng.uniform(0.6, 1.0, n)
        if s_wave > 0:
            out += S_WAVE * s_wave * (np.sin(2 * math.pi * 3.1 * k) + 0.6 * np.sin(2 * math.pi * 5.7 * k + 1))
        return out + self.rng.normal(0, SENSOR, n)

    def step(self, dt: float, s_wave: float = 0.0, p_wave: bool = False) -> bool:
        """`s_wave`: cât de tare se zguduie, 0…1. Întoarce True când pornește alarma."""
        n = round(dt * FS)
        x = self._shake(n, s_wave, p_wave)
        self.t += n / FS
        self.data = [*self.data, *x][-round(WINDOW * FS):]
        e = float(np.mean(x**2))
        if self.short is None:
            self.short = self.long = e
        self.short += (e - self.short) * dt / STA
        quiet = self.alarm_at is None or self.t - self.alarm_at > 12.0
        if quiet:  # media lungă nu învață din cutremur
            self.long += (e - self.long) * dt / min(LTA, max(self.t, 0.5))
        self.ratio = self.short / max(self.long, 1e-9)
        if quiet and self.t > 4.0 and self.ratio > TRIGGER:
            self.alarm_at = self.t
            return True
        return False

    def damaged(self):
        """Replica s-a terminat: clădirea a pierdut din rigiditate; frecvența se măsoară de la capăt."""
        self.f = NATURAL * (1 - LOSS)
        self.data, self.after, self.hit = [], None, True

    def spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        """Frecvențele 1–15 Hz și amplitudinea, 0…1."""
        x = np.array(self.data)
        if len(x) < 2 * FS:
            return np.zeros(0), np.zeros(0)
        n = 16384
        a = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n))
        f = np.fft.rfftfreq(n, 1 / FS)
        k = (f >= 1) & (f <= 15)
        return f[k], a[k] / max(a[k].max(), 1e-9)

    def frequency(self) -> float | None:
        """Frecvența proprie măsurată [Hz]: centrul vârfului din spectru."""
        if len(self.data) < NEED * FS:
            return None
        f, a = self.spectrum()
        k = np.abs(f - f[a.argmax()]) < 0.4
        return float((f[k] * a[k] ** 2).sum() / (a[k] ** 2).sum())
