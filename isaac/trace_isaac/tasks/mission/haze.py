"""Praful ridicat de replică, așa cum se vede: ceață în toată încăperea, fire de praf în raza lanternei, camera robotului acoperită.

Cât de des e vine din același coeficient de atenuare [1/m] care orbește camera de adâncime (`onboard.py`), deci imaginea și senzorii
arată același praf. Ceața e cea simplă a RTX; dacă versiunea de Isaac nu o are, rămân firele de praf și vălul din camera robotului.
"""
from __future__ import annotations

import math

import numpy as np

from .aftershock import LAYERS, MOTES

ROOT = "/World/TraceVisual/praf_aer"
COLOR = (0.50, 0.45, 0.38)
MAIN = 0.5  # camera principală stă la 2.4 m în spatele robotului: cu praful întreg nu s-ar mai vedea el
CLEAR = 0.03  # [1/m] sub atât nu se mai desenează nimic


class Haze:
    def __init__(self, stage, half: float, height: float, seed: int = 8):
        from pxr import Gf, UsdGeom, Vt  # noqa: PLC0415

        self.Gf, self.UG, self.half, self.height = Gf, UsdGeom, half, height
        rng = np.random.default_rng(seed)
        self.layers = []
        for i in range(LAYERS):
            g = UsdGeom.Points.Define(stage, f"{ROOT}/strat_{i}")
            p = np.c_[rng.uniform(-3.5, 3.5, MOTES), rng.uniform(-half + 0.1, half - 0.1, MOTES), rng.uniform(0.1, height - 0.1, MOTES)]
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))
            g.CreateWidthsAttr(Vt.FloatArray.FromNumpy(rng.uniform(0.002, 0.006, MOTES).astype(np.float32)))
            g.SetWidthsInterpolation("vertex")
            g.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.80, 0.72)])
            self.layers.append([UsdGeom.Imageable(g.GetPrim()), g.AddTranslateOp(), rng.uniform(0, 6.28), False])
            self.layers[-1][0].MakeInvisible()
        self.settings = None
        try:
            import carb.settings  # noqa: PLC0415

            self.settings = carb.settings.get_settings()
            for key, value in (("enabled", False), ("fogStartDist", 0.0), ("fogColor", list(COLOR)), ("fogColorIntensity", 0.35)):
                self.settings.set(f"/rtx/fog/{key}", value)
        except Exception as e:  # noqa: BLE001
            self.settings = None
            print(f"[TRACE] ceața RTX nu e disponibilă ({type(e).__name__}: {e}); rămân firele de praf")
        self.t, self.fog, self.at, self.top = 0.0, 0.0, 0.0, 1.3

    def start(self, x: float, room, top: float):
        """`room`: (x0, x1) încăperea; `top`: atenuarea cea mai mare, la care sunt pline toate straturile."""
        self.at = min(max(x, room[0] + 3.5), room[1] - 3.5) if room[1] - room[0] > 7.0 else (room[0] + room[1]) / 2
        self.span = min(1.0, (room[1] - room[0]) / 7.0 * 0.97)
        self.top = top

    def update(self, k: float, dt: float, outside: bool, view=None):
        """`k`: atenuarea prin praf [1/m]; `outside`: camera principală e în afara blocului; `view`: camera robotului."""
        self.t += dt
        for i, layer in enumerate(self.layers):
            show = k > max(CLEAR, self.top * 0.75 * (i / LAYERS) ** 1.5)
            if show != layer[3]:
                layer[3] = show
                (layer[0].MakeVisible if show else layer[0].MakeInvisible)()
            if show:  # plutește încet; se mută tot stratul, punctele nu se retrimit la placa video
                a = 0.35 * self.t + layer[2]
                layer[1].Set(self.Gf.Vec3d(self.at + 0.12 * math.sin(a), 0.06 * math.sin(1.3 * a), 0.05 * math.sin(0.7 * a)))
        fog = 0.0 if outside or k < CLEAR else MAIN * k
        if self.settings is not None and (abs(fog - self.fog) > 0.04 * self.fog or (fog == 0.0) != (self.fog == 0.0)):
            if (fog == 0.0) != (self.fog == 0.0):
                self.settings.set("/rtx/fog/enabled", fog > 0.0)
            if fog > 0.0:  # la distanța la care aerul curat ar lăsa 5 % din lumină, ceața e plină
                self.settings.set("/rtx/fog/fogEndDist", float(min(3.0 / fog, 60.0)))
                self.settings.set("/rtx/fog/fogDistanceDensity", 0.95)
            self.fog = fog
        if view is not None:
            view.veil(0.0 if k < CLEAR else 0.75 * (1.0 - math.exp(-1.6 * (1.0 - MAIN) * k)))
