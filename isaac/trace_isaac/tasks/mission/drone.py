"""Drona de recunoaștere, partenera robotului: vede de sus ce el nu poate vedea de dedesubt.

1. Decolează la start și înconjoară blocul; punctele scanate apar pe harta din browser.
2. Trece peste acoperiș și caută locuri lăsate (`weak_spot`). Robotul primește locul: nu rămâne sub el la o replică sau la „stop”.
3. Stă deasupra robotului, ca releu radio, și după o replică măsoară din nou acoperișul; robotul pornește abia după ce primește rezultatul.
4. După raport însoțește primul salvator.

Nu are fizică, dar măsurătorile sunt raze trimise prin scenă, cu zgomot, nu valori scrise dinainte.
"""
from __future__ import annotations

import math

import numpy as np
import trimesh

ROOT = "/World/TraceVisual/drona"
CLIMB, SHOT = 1.5, 11.0  # [s] decolarea; cât o urmărește camera principală la început
SCAN_DT, SCAN_FAR = 0.25, 30.0
LAP_END = 14.0  # [s] s-a terminat turul; urmează acoperișul
OVER = 2.2  # [m] cât stă deasupra acoperișului
SPEED, ACCEL = 4.5, 4.0  # [m/s], [m/s²]
REACH = 4.0  # [m] cât de departe poate fi drona ca să măsoare acoperișul de deasupra robotului
NOISE = 0.015  # [m] zgomotul unei distanțe măsurate
BIN, SAG = 0.25, 0.35  # [m] lățimea unei felii de acoperiș; cât de lăsat e un loc ca să conteze


def weak_spot(points) -> dict | None:
    """Cel mai lăsat loc din acoperiș, de-a lungul drumului robotului: {x0, x1, adancime}, sau None dacă e drept."""
    p = np.asarray(points, float).reshape(-1, 3)
    p = p[np.abs(p[:, 1]) < 1.5]
    if len(p) < 50:
        return None
    bins = np.floor(p[:, 0] / BIN).astype(int)
    xs = [b for b in range(bins.min(), bins.max() + 1) if (bins == b).sum() >= 3]
    z = np.array([np.median(p[bins == b, 2]) for b in xs])
    sag = np.median(z) - z
    low = [b for b, s in zip(xs, sag) if s > SAG]
    groups: list[list[int]] = []
    for b in low:
        if groups and b - groups[-1][-1] <= 2:
            groups[-1].append(b)
        else:
            groups.append([b])
    groups = [g for g in groups if g[0] > xs[0] + 4 and g[-1] < xs[-1] - 4]  # marginile blocului sunt oricum rupte
    if not groups:
        return None
    worst = max(groups, key=lambda g: max(sag[xs.index(b)] for b in g))
    return {"x0": round(worst[0] * BIN, 2), "x1": round((worst[-1] + 1) * BIN, 2),
            "adancime": round(float(max(sag[xs.index(b)] for b in worst)), 2)}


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
        self.front, self.back = float(lo[0]), float(hi[0])
        self.vel, self.job = np.zeros(3), "tur"  # „tur”, „acoperis”, „releu”
        self.cloud: list[np.ndarray] = []
        self.weak: dict | None = None
        self.surveyed = False  # a terminat acoperișul; `weak` e valabil
        self._place(0.02, None)

    def _place(self, dt, follow):
        if self.job == "tur" and self.t < LAP_END:
            p, yaw = path(self.t, self.center, self.radius, self.top, self.start)
            self.vel = (p - self.pos) / dt
        else:
            if self.job == "tur":
                self.job, self.leg = "acoperis", 0
            legs = (np.array([self.front + 0.8, 0.0, self.top + OVER]), np.array([self.back - 0.8, 0.0, self.top + OVER]))
            goal = legs[min(self.leg, 1)] if self.job == "acoperis" or follow is None else np.array([follow[0], follow[1], self.top + OVER])
            d = goal - self.pos
            dist = float(np.linalg.norm(d))
            if self.job == "acoperis" and dist < 0.5:
                self.leg += 1
                if self.leg == 2:
                    self.job, self.surveyed = "releu", True
                    self.weak = weak_spot(np.concatenate(self.cloud)) if self.cloud else None
            want = d / max(dist, 1e-6) * min(SPEED, math.sqrt(2 * 0.6 * ACCEL * dist))
            dv = want - self.vel
            n = float(np.linalg.norm(dv))
            self.vel = self.vel + dv * min(1.0, ACCEL * dt / max(n, 1e-6))
            p = self.pos + self.vel * dt
            turn = (0.0 - self.yaw + math.pi) % (2 * math.pi) - math.pi  # cu botul spre interiorul blocului
            yaw = self.yaw + float(np.clip(turn, -1.5 * dt, 1.5 * dt))
        v = self.vel
        self.pos, self.yaw = p, yaw
        ahead = v[0] * math.cos(yaw) + v[1] * math.sin(yaw)
        side = -v[0] * math.sin(yaw) + v[1] * math.cos(yaw)
        lean = [float(np.clip(k * 3.0, -16, 16)) for k in (-side, ahead)]
        self.move.Set(self.Gf.Vec3d(*map(float, p)))
        self.turn.Set(self.Gf.Vec3f(lean[0], lean[1], math.degrees(yaw)))
        for i, r in enumerate(self.rotors):
            r.Set(float((self.t * 2900 * (-1) ** i + 40 * i) % 360))

    def update(self, dt: float, follow=None) -> np.ndarray | None:
        """Un pas; `follow` = (x, y) deasupra cui stă după ce termină acoperișul. Întoarce punctele scanate acum, dacă e momentul."""
        self.t += dt
        self._place(dt, follow)
        if self.cast is None or self.t < CLIMB or self.job == "releu" or self.t - self.t_scan < SCAN_DT:
            return None
        self.t_scan = self.t
        a = self.rng.uniform(0, 0.16)
        d = self.rays @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
        r, _ = self.cast(self.pos, d, SCAN_FAR)
        r = r + self.rng.normal(0, NOISE, len(r)) * (r < SCAN_FAR - 0.1)
        p = (self.pos + d * r[:, None])[r < SCAN_FAR - 0.1]
        if self.job == "acoperis":
            self.cloud.append(p[p[:, 2] > 0.5 * self.top])
        return p[p[:, 2] > 0.25]  # pământul din jur nu ajută pe hartă

    def roof(self, x: float, y: float) -> np.ndarray | None:
        """Înălțimile acoperișului în 49 de puncte fixe, pe 2 × 2 m în jurul lui (x, y); None dacă drona nu e deasupra.

        Aceleași puncte înainte și după replică: altfel, mutarea dronei ar părea o mișcare a acoperișului."""
        if self.cast is None or math.hypot(self.pos[0] - x, self.pos[1] - y) > REACH:
            return None
        g = np.linspace(-1, 1, 7)
        z = []
        for a in g:
            for b in g:
                r, _ = self.cast(np.array([x + a, y + b, self.pos[2]]), np.array([[0.0, 0.0, -1.0]]), SCAN_FAR)
                z.append(self.pos[2] - r[0] + self.rng.normal(0, NOISE))
        return np.array(z)

    def view(self) -> tuple[np.ndarray, np.ndarray]:
        """(ochiul, ținta) camerei care urmărește drona: din spatele ei, cu blocul în cadru."""
        out = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        eye = self.pos + np.array([*(-2.6 * out), 0.9])
        target = self.pos + np.array([*(3.0 * out), -1.6 * min(self.pos[2] / 4.0, 1.0)])
        return eye, target
