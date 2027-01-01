"""Replica seismică: podeaua se mișcă sub robot, lumina pâlpâie, cad bucăți de tencuială, iar praful umple camera.

Podeaua din simulare nu se poate clătina, deci calculul se face din reperul ei: accelerația solului apare ca o accelerație
opusă, aceeași pentru toate corpurile (`ground_acc`, `Shaker`). Pentru robot e identic cu o podea care se mișcă: trebuie să-și
țină echilibrul, iar tălpile pot aluneca. Plăcile nu se mișcă, iar bucățile care cad și praful sunt doar vizuale.
"""
from __future__ import annotations

import math

import numpy as np
import trimesh

ROOT = "/World/TraceVisual/replica"
TIME, AFTER = 4.0, 2.0  # [s] cât ține zguduitura; cât mai așteaptă robotul după ea
CHUNKS, DUST = 26, 900
PEAK = 1.0  # [m/s²] accelerația maximă a solului, ~0.1 g: o replică puternică, de gradul VII
WAVES = ((1.3, 0.55, 0.0), (2.4, 0.35, 1.1), (3.9, 0.10, 2.3))  # (frecvența [Hz], ponderea, faza)
MOTES, LAYERS = 420, 6  # firele de praf dintr-un strat; straturile dispar pe rând, cât se așază praful
REBOUND = 0.22  # cât din viteză păstrează o bucată de tencuială după ce lovește podeaua
AHEAD = 3.2  # [m] până unde în jurul robotului cad bucăți


def strength(t: float) -> float:
    """Cât de tare se zguduie, 0…1: începe brusc și se stinge treptat."""
    return 0.0 if not 0.0 <= t < TIME else min(t / 0.25, 1.0) * (1.0 - t / TIME) ** 0.7


def ground_acc(t: float, peak: float = PEAK) -> np.ndarray:
    """Accelerația podelei [m/s²] la momentul t: mai ales orizontală, pe două direcții cu faze diferite."""
    def wave(shift):
        return sum(w * math.sin(2 * math.pi * f * t + p + shift) for f, w, p in WAVES)

    return peak * strength(t) * np.array([wave(0.0), 0.8 * wave(1.9), 0.3 * wave(0.7)])


class Shaker:
    """Mișcă podeaua sub robot și sub lucrurile libere (cărămizi, pachet)."""

    def __init__(self, robot, loose=(), peak: float = PEAK):
        self.bodies, self.peak, self.acc = [robot, *loose], peak, np.zeros(3)

    def step(self, t: float | None, dt: float):
        """`t`: de când a început zguduitura, None = nu e."""
        self.acc = np.zeros(3) if t is None or self.peak <= 0 else ground_acc(t, self.peak)
        if not self.acc.any():
            return
        import torch  # noqa: PLC0415

        for b in self.bodies:
            v = b.data.root_com_vel_w.torch[:1].clone()
            v[0, :3] -= torch.tensor((self.acc * dt).tolist(), device=v.device, dtype=v.dtype)
            b.write_root_velocity_to_sim_index(root_velocity=v, env_ids=torch.arange(1, device=v.device))


def shake(t: float) -> np.ndarray:
    """Deplasarea camerei [m]: câteva oscilații cu frecvențe diferite, ca la un cutremur."""
    a = 0.035 * strength(t)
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
        self.roll, self.away = self.rng.uniform(0.02, 0.14, CHUNKS), self.rng.uniform(0, 2 * math.pi, CHUNKS)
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
            z, out = max(self.height - 4.9 * dt * dt, low) if dt > 0 else self.height + 0.3, 0.0  # înainte să cadă e în placă
            turned = min(dt, floor)
            if dt > floor:  # sare o dată și se rostogolește puțin, apoi rămâne unde s-a oprit
                up = REBOUND * 9.81 * floor
                hop, s = 2 * up / 9.81, dt - floor
                z = low + max(up * s - 4.9 * s * s, 0.0) if s < hop else low
                out = self.roll[k] * (1 - math.exp(-4 * s))
                turned += 0.25 * (1 - math.exp(-4 * s))
            a = self.away[k]
            move.Set(self.Gf.Vec3d(float(self.xy[k, 0] + out * math.cos(a)), float(self.xy[k, 1] + out * math.sin(a)), z))
            turn.Set(self.Gf.Vec3f(*map(float, self.spin[k] * turned)))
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
