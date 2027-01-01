"""Drona de recunoaștere: decolează la start, înconjoară blocul și îl scanează de sus, cât robotul străbate curtea.

Doar vizual (nu are fizică). Punctele scanate apar pe harta din browser, înaintea celor văzute de robot în interior.
"""
from __future__ import annotations

import math

import numpy as np
import trimesh

ROOT = "/World/TraceVisual/drona"
CLIMB, SHOT = 1.5, 11.0  # [s] decolarea; cât o urmărește camera principală la început
SCAN_DT, SCAN_FAR = 0.25, 30.0


def path(t: float, center, radius, top: float, start) -> tuple[np.ndarray, float]:
    """(poziția, direcția de zbor) la momentul t: decolare, un tur în jurul blocului, apoi rămâne deasupra intrării."""
    lap = 13.0
    a0 = math.atan2(start[1] - center[1], start[0] - center[0])

    def at(s):
        u = min(max((s - CLIMB * 0.6) / lap, 0.0), 1.0)
        u = u * u * (3 - 2 * u)
        a = a0 + 2 * math.pi * u
        ring = np.array([center[0] + radius[0] * math.cos(a), center[1] + radius[1] * math.sin(a), top + 1.5])
        w = min(max(s / (CLIMB * 2.2), 0.0), 1.0)
        w = w * w * (3 - 2 * w)
        p = np.array([*start, 0.12]) * (1 - w) + ring * w
        p[2] += 0.05 * math.sin(2.1 * s) * w
        return p

    p, q = at(t), at(t + 0.1)
    look = np.array(center[:2]) - p[:2]  # botul spre bloc
    return p, math.atan2(look[1], look[0]) if np.linalg.norm(q[:2] - p[:2]) < 3 else 0.0


def shapes() -> dict[str, trimesh.Trimesh]:
    mk, join = trimesh.creation, trimesh.util.concatenate
    body = mk.icosphere(subdivisions=3, radius=1.0)
    body.apply_scale((0.17, 0.11, 0.055))
    arms, motors, legs = [], [], []
    for a in (45, 135, 225, 315):
        c, s = math.cos(math.radians(a)) * 0.27, math.sin(math.radians(a)) * 0.27
        arms.append(mk.cylinder(0.012, segment=((c * 0.25, s * 0.25, 0.01), (c, s, 0.03)), sections=10))
        motors.append(mk.cylinder(0.022, 0.05, sections=16).apply_translation((c, s, 0.04)))
        legs.append(mk.cylinder(0.006, segment=((c * 0.45, s * 0.45, 0), (c * 0.6, s * 0.6, -0.11)), sections=8))
    eye = mk.icosphere(subdivisions=2, radius=0.035).apply_translation((0.13, 0, -0.045))
    return {"corp": body, "brate": join(arms), "motoare": join([*motors, *legs, eye])}


class Drone:
    def __init__(self, stage, start, boxes, cast=None):
        """`boxes`: cutiile blocului (x0, y0, z0, x1, y1, z1); `cast(origine, direcții, departe)` → distanțe."""
        from pxr import Gf, UsdGeom, UsdLux  # noqa: PLC0415

        from .viewer import _write_mesh  # noqa: PLC0415

        self.Gf, self.start, self.cast = Gf, start, cast
        lo, hi = boxes[:, :3].min(0), boxes[:, 3:].max(0)
        self.center, self.top = (lo + hi) / 2, float(hi[2])
        self.radius = (hi - lo)[:2] / 2 + 3.5
        xf = UsdGeom.Xform.Define(stage, ROOT)
        self.move, self.turn = xf.AddTranslateOp(), xf.AddRotateXYZOp()
        for (name, mesh), color in zip(shapes().items(), ((0.80, 0.07, 0.04), (0.07, 0.07, 0.08), (0.05, 0.05, 0.05))):
            _write_mesh(stage, f"{ROOT}/{name}", mesh, color)
        self.rotors = []
        for i, a in enumerate((45, 135, 225, 315)):
            blade = trimesh.util.concatenate([trimesh.creation.box((0.26, 0.018, 0.003)), trimesh.creation.cylinder(0.01, 0.01)])
            g = _write_mesh(stage, f"{ROOT}/elice_{i}", blade, (0.02, 0.02, 0.02))
            g.AddTranslateOp().Set(Gf.Vec3d(0.27 * math.cos(math.radians(a)), 0.27 * math.sin(math.radians(a)), 0.07))
            self.rotors.append(g.AddRotateZOp())
        lamp = UsdLux.SphereLight.Define(stage, f"{ROOT}/lumina")
        lamp.CreateRadiusAttr(0.02)
        lamp.CreateIntensityAttr(20000.0)
        lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.25, 0.1))
        lamp.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.08))
        az, tilt = np.meshgrid(np.radians(np.arange(0, 360, 5)), np.radians([6, 14, 22, 30, 38, 46, 54, 61, 67]))
        self.rays = np.stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)], -1).reshape(-1, 3)
        self.t, self.t_scan, self.pos, self.yaw = 0.0, 0.0, np.array([*start, 0.12]), 0.0
        self.rng = np.random.default_rng(1)
        self._place()

    def _place(self):
        p, yaw = path(self.t, self.center, self.radius, self.top, self.start)
        v = (p - self.pos) / 0.02
        self.pos, self.yaw = p, yaw
        ahead = v[0] * math.cos(yaw) + v[1] * math.sin(yaw)
        side = -v[0] * math.sin(yaw) + v[1] * math.cos(yaw)
        lean = [float(np.clip(k * 3.0, -16, 16)) for k in (-side, ahead)]
        self.move.Set(self.Gf.Vec3d(*map(float, p)))
        self.turn.Set(self.Gf.Vec3f(lean[0], lean[1], math.degrees(yaw)))
        for i, r in enumerate(self.rotors):
            r.Set(float((self.t * 2900 * (-1) ** i + 40 * i) % 360))

    def update(self, dt: float) -> np.ndarray | None:
        """Un pas; întoarce punctele scanate acum, dacă e momentul."""
        self.t += dt
        self._place()
        if self.cast is None or self.t < CLIMB or self.t > 16.0 or self.t - self.t_scan < SCAN_DT:
            return None
        self.t_scan = self.t
        a = self.rng.uniform(0, 0.16)
        d = self.rays @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
        r, _ = self.cast(self.pos, d, SCAN_FAR)
        p = (self.pos + d * r[:, None])[r < SCAN_FAR - 0.1]
        return p[p[:, 2] > 0.25]  # pământul din jur nu ajută pe hartă

    def view(self) -> tuple[np.ndarray, np.ndarray]:
        """(ochiul, ținta) camerei care urmărește drona: din spatele ei, cu blocul în cadru."""
        out = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        eye = self.pos + np.array([*(-2.6 * out), 0.9])
        target = self.pos + np.array([*(3.0 * out), -1.6 * min(self.pos[2] / 4.0, 1.0)])
        return eye, target
