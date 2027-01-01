"""Replica seismică: imaginea se zguduie, lumina pâlpâie, cad praf și bucăți mici de tencuială.

Doar vizual: plăcile și fizica robotului nu se schimbă, deci misiunea nu depinde de noroc. Robotul reacționează ca la una
adevărată (se oprește, așteaptă, măsoară din nou tavanul), iar raportul cere reevaluarea clădirii.
"""
from __future__ import annotations

import math

import numpy as np
import trimesh

ROOT = "/World/TraceVisual/replica"
TIME, AFTER = 4.0, 2.0  # [s] cât ține zguduitura; cât mai așteaptă robotul după ea
CHUNKS, DUST = 26, 900
AHEAD = 3.2  # [m] până unde în jurul robotului cad bucăți


def strength(t: float) -> float:
    """Cât de tare se zguduie, 0…1: începe brusc și se stinge treptat."""
    return 0.0 if not 0.0 <= t < TIME else min(t / 0.25, 1.0) * (1.0 - t / TIME) ** 0.7


def shake(t: float) -> np.ndarray:
    """Deplasarea camerei [m]: câteva oscilații cu frecvențe diferite, ca la un cutremur."""
    a = 0.055 * strength(t)
    return a * np.array([math.sin(41 * t) + 0.5 * math.sin(67 * t + 1), math.sin(37 * t + 2) + 0.5 * math.sin(73 * t), 0.7 * math.sin(53 * t + 1)])


class Aftershock:
    """`rooms`: [(x0, x1)]; `half`: jumătate din lățime; `height`: tavanul; `keep_out`: [(x, y, rază)] unde nu cade nimic."""

    def __init__(self, stage, rooms, half: float, height: float, seed: int = 5):
        from pxr import Gf, UsdGeom, Vt  # noqa: PLC0415

        self.Gf, self.Vt, self.UG, self.stage = Gf, Vt, UsdGeom, stage
        self.rooms, self.half, self.height = rooms, half, height
        self.rng = np.random.default_rng(seed)
        self.t = None
        self.root = UsdGeom.Xform.Define(stage, ROOT)
        self.ops = []
        for i in range(CHUNKS):
            size = self.rng.uniform(0.012, 0.04, 3)
            m = trimesh.convex.convex_hull(self.rng.normal(0, 1, (14, 3)) * size)
            g = UsdGeom.Mesh.Define(stage, f"{ROOT}/bucata_{i}")
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertices, np.float32)))
            g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
            g.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(m.faces, np.int32).ravel().tolist()))
            g.CreateSubdivisionSchemeAttr("none")
            shade = float(self.rng.uniform(0.5, 0.8))
            g.CreateDisplayColorAttr([Gf.Vec3f(shade, shade * 0.97, shade * 0.92)])
            self.ops.append((g.AddTranslateOp(), g.AddRotateXYZOp(), float(-m.vertices[:, 2].min())))
        self.dust = UsdGeom.Points.Define(stage, f"{ROOT}/praf")
        self.dust.CreateDisplayColorAttr([Gf.Vec3f(0.78, 0.74, 0.68)])
        self.dust.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.zeros((DUST, 3), np.float32)))  # din prima clipă câte o mărime pe punct
        self.dust.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.full(DUST, 0.005, np.float32)))
        self.dust.SetWidthsInterpolation("vertex")
        self.root.MakeInvisible()

    def start(self, x: float, y: float, keep_out=()):
        room = min(self.rooms, key=lambda r: max(r[0] - x, x - r[1], 0.0))  # din curte sau de sub plăci: cea mai apropiată
        x0, x1 = max(room[0] + 0.1, x - AHEAD), min(room[1] - 0.1, x + AHEAD)
        if x1 - x0 < 1.0:
            x0, x1 = room[0] + 0.1, room[1] - 0.1

        def spots(n):
            p = np.c_[self.rng.uniform(x0, x1, 8 * n), self.rng.uniform(-self.half + 0.1, self.half - 0.1, 8 * n)]
            for cx, cy, r in keep_out:
                far = np.hypot(p[:, 0] - cx, p[:, 1] - cy) > r
                p = p[far] if far.any() else p
            return np.resize(p, (n, 2))

        self.xy, self.fall = spots(CHUNKS), self.rng.uniform(0.1, TIME * 0.7, CHUNKS)
        self.spin = self.rng.uniform(-500, 500, (CHUNKS, 3))
        streams = spots(14)  # praful curge din câteva crăpături
        self.dust_xy = streams[self.rng.integers(0, 14, DUST)] + self.rng.normal(0, 0.05, (DUST, 2))
        self.dust_t = self.rng.uniform(0, TIME * 0.9, DUST)
        self.dust_v, self.drift = self.rng.uniform(0.5, 1.3, DUST), self.rng.normal(0, 0.10, (DUST, 2))
        self.dust.GetWidthsAttr().Set(self.Vt.FloatArray.FromNumpy(self.rng.uniform(0.003, 0.010, DUST).astype(np.float32)))
        self.t = 0.0
        self._place()
        self.root.MakeVisible()

    @property
    def active(self) -> bool:
        """Robotul stă pe loc."""
        return self.t is not None and self.t < TIME + AFTER

    def _place(self):
        for k, (move, turn, low) in enumerate(self.ops):
            dt = max(self.t - self.fall[k], 0.0)
            floor = math.sqrt(2 * (self.height - low) / 9.81)
            z = max(self.height - 4.9 * dt * dt, low) if dt > 0 else self.height + 0.3  # înainte să cadă e în placă
            move.Set(self.Gf.Vec3d(float(self.xy[k, 0]), float(self.xy[k, 1]), z))
            turn.Set(self.Gf.Vec3f(*map(float, self.spin[k] * min(dt, floor))))
        dt = self.t - self.dust_t
        z = self.height - self.dust_v * np.maximum(dt, 0)
        p = np.c_[self.dust_xy + self.drift * np.maximum(dt, 0)[:, None], np.maximum(z, 0.004)]
        p[dt <= 0, 2] = self.height + 0.3
        self.dust.GetPointsAttr().Set(self.Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))

    def update(self, dt: float) -> tuple[np.ndarray, float]:
        """(deplasarea camerei, factorul luminii)."""
        if self.t is None or self.t > TIME + 5.0:
            return np.zeros(3), 1.0
        self.t += dt
        self._place()
        s = strength(self.t)
        flick = 1.0 if s < 0.05 else float(1.0 - s * (0.55 + 0.45 * math.sin(31 * self.t) * math.sin(11 * self.t + 1)))
        return shake(self.t), max(flick, 0.08)
