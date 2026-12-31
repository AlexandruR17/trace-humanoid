"""Respirația victimei din camera de adâncime: pieptul se ridică și coboară cu câțiva milimetri.

  * măsurătoarea: distanța medie până la piept minus distanța medie până la podeaua de lângă victimă. Diferența scoate
    cea mai mare parte din legănarea robotului, care mișcă la fel ambele zone;
  * analiza: pentru fiecare frecvență posibilă se potrivește o sinusoidă + o dreaptă (cele mai mici pătrate) și se
    păstrează cea mai bună; rezultatul e acceptat doar dacă explică semnalul mult mai bine decât zgomotul.

În simulare, mișcarea pieptului vine dintr-un model (`ChestModel`), nu dintr-o victimă reală.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RATES = np.arange(5.0, 45.0, 0.25)  # [respirații/min] căutate


@dataclass
class ChestModel:
    """Mișcarea pieptului și ce vede camera."""

    rate: float = 20.0  # [respirații/min]
    amplitude: float = 0.005  # [m] jumătate din mișcarea totală
    sway: float = 0.006  # [m] legănarea robotului care stă în picioare
    residual: float = 0.06  # cât din legănare rămâne după scăderea podelei (cele două zone nu sunt paralele)
    noise: float = 0.0008  # [m] zgomotul mediei pe o zonă, un cadru

    def sample(self, t: float, rng) -> tuple[float, float]:
        """(piept, podea): abaterile distanțelor măsurate la momentul t [m]."""
        s = self.sway * (np.sin(2 * np.pi * 0.31 * t + 0.4) + 0.5 * np.sin(2 * np.pi * 0.83 * t))
        ph = 2 * np.pi * self.rate / 60 * t
        chest = self.amplitude * (np.sin(ph) + 0.2 * np.sin(2 * ph + 0.6)) + (1 + self.residual) * s
        return chest + rng.normal(0, self.noise), s + rng.normal(0, self.noise)


@dataclass
class Breathing:
    rate: float  # [respirații/min]
    amplitude: float  # [m] mișcarea totală a pieptului
    ratio: float  # cât de clar e semnalul față de rest (statistica F)
    found: bool


def analyse(t, chest, floor, min_ratio: float = 25.0, min_amplitude: float = 0.0012) -> Breathing:
    t = np.asarray(t, float) - t[0]
    y = np.asarray(chest, float) - np.asarray(floor, float)
    n = len(t)
    if n < 40 or t[-1] < 8.0:
        return Breathing(0.0, 0.0, 0.0, False)
    base = np.stack([np.ones(n), t - t.mean()], 1)
    rss0 = np.sum((y - base @ np.linalg.lstsq(base, y, rcond=None)[0]) ** 2)
    best = (np.inf, 0.0, 0.0)
    for r in RATES[RATES >= 60 * 1.3 / t[-1]]:  # cel puțin 1.3 respirații în fereastră
        w = 2 * np.pi * r / 60 * t
        a = np.c_[base, np.sin(w), np.cos(w)]
        c = np.linalg.lstsq(a, y, rcond=None)[0]
        rss = np.sum((y - a @ c) ** 2)
        if rss < best[0]:
            best = (rss, r, 2 * float(np.hypot(c[2], c[3])))
    ratio = float((rss0 - best[0]) / 2 / max(best[0] / (n - 4), 1e-15))
    return Breathing(float(best[1]), best[2], ratio, ratio > min_ratio and best[2] > min_amplitude)


def triage(responds: bool, b: Breathing) -> tuple[str, str]:
    """(culoare, motiv), după regulile START pentru cineva care nu poate merge. Robotul nu declară niciodată decesul."""
    if not responds:
        return "roșu", "nu răspunde la voce" + (
            f", respiră rar ({b.rate:.0f}/min)" if b.found and b.rate < 12 else f", respiră ({b.rate:.0f}/min)" if b.found
            else ", iar respirația nu poate fi confirmată")
    if b.found and b.rate > 30:
        return "roșu", f"respiră prea repede ({b.rate:.0f}/min)"
    if not b.found:
        return "roșu", "răspunde, dar respirația nu poate fi confirmată"
    return "galben", "răspunde, respiră normal, dar nu poate ieși fără ajutor"
