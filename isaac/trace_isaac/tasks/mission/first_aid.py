"""Primul ajutor dat de salvatori: butelie și mască de oxigen, apoi folia termică derulată peste victimă.

Doar vizual. Folia e așezată pe forma reală a corpului (o plasă care cade peste modelul victimei), iar derularea e o
succesiune de fâșii cu un sul în față. Salvatorul stă în genunchi cât durează (`rescuers.py`).
"""
from __future__ import annotations

import math

import numpy as np
import trimesh

from . import people

ROOT = "/World/TraceVisual/prim_ajutor"
VICTIMS = (("victima", people.POSE_VICTIM, 4.95), ("victima_2", people.POSE_VICTIM2, math.inf))  # x până la care încape folia
MASK_AT, FOIL_AT, FOIL_TIME, DONE_AT = 1.0, 2.2, 2.0, 5.0  # [s] de când salvatorul a îngenuncheat
STRIPS, CELL, HALF = 12, 0.025, 0.46  # fâșii; [m] celula plasei; [m] jumătate din lățimea foliei
LOOKS = {"folie": dict(color=(0.95, 0.66, 0.16), rough=0.24, metal=1.0), "masca": dict(color=(0.55, 0.85, 0.72), rough=0.2),
         "butelie": dict(color=(0.92, 0.93, 0.95), rough=0.35, metal=0.2), "verde": dict(color=(0.03, 0.42, 0.20), rough=0.4),
         "geanta": dict(color=(0.75, 0.05, 0.04), rough=0.75)}


def drape(body: np.ndarray, x0: float, x1: float, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Înălțimea foliei pe o grilă (x, y): atinge corpul, apoi coboară până la podea."""
    from scipy.ndimage import gaussian_filter, grey_dilation  # noqa: PLC0415

    cy = float(np.median(body[:, 1]))
    xs, ys = np.arange(x0, x1 + CELL / 2, CELL), cy + np.arange(-HALF, HALF + CELL / 2, CELL)
    z = np.zeros((len(xs), len(ys)))
    i, j = np.round((body[:, 0] - x0) / CELL).astype(int), np.round((body[:, 1] - ys[0]) / CELL).astype(int)
    ok = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(ys)) & (abs(body[:, 1] - cy) < HALF - 0.08)
    np.maximum.at(z, (i[ok], j[ok]), body[ok, 2])
    z = grey_dilation(z, size=(5, 5))
    for _ in range(40):  # panta maximă a materialului întins
        up = np.pad(z, 1, mode="edge")
        z = np.maximum.reduce([z, up[2:, 1:-1] - 1.7 * CELL, up[:-2, 1:-1] - 1.7 * CELL, up[1:-1, 2:] - 1.7 * CELL, up[1:-1, :-2] - 1.7 * CELL])
    top = z
    z = np.maximum(gaussian_filter(z, 1.0), top - 0.004)
    crease = gaussian_filter(rng.normal(0, 1, z.shape), 1.1)
    return xs, ys, z + 0.014 + 0.007 * crease / crease.std() * (0.4 + 0.6 * (z > 0.03))


def sheet(xs, ys, z) -> trimesh.Trimesh:
    n, m = z.shape
    p = np.stack([*np.meshgrid(xs, ys, indexing="ij"), z], -1).reshape(-1, 3)
    a = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    return trimesh.Trimesh(p, np.r_[np.c_[a, a + m, a + 1], np.c_[a + 1, a + m, a + m + 1]], process=False)


def frame(z_axis) -> np.ndarray:
    """Rotație cu axa z pe direcția dată."""
    w = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    u = np.cross([0, 0, 1] if abs(w[2]) < 0.9 else [1, 0, 0], w)
    u /= np.linalg.norm(u)
    m = np.eye(4)
    m[:3, :3] = np.stack([u, np.cross(w, u), w], 1)
    return m


def face(body: np.ndarray, pose: dict) -> tuple[np.ndarray, np.ndarray]:
    """(gura, direcția în care privește) pentru un om întins cu capul spre −x."""
    turn = people.euler((0, 0, 90)) @ people.euler((-90, 0, 0)) @ people.euler(pose.get("Spine01", (0, 0, 0))) @ people.euler(pose["Head"])
    look, chin = turn @ np.array([0, -1.0, 0]), turn @ np.array([0, 0, -1.0])
    head = body[body[:, 0] < body[:, 0].min() + 0.22]
    c = (head.min(0) + head.max(0)) / 2
    side = np.cross(look, chin)
    near = head[abs((head - c) @ side) < 0.025]  # profilul din mijlocul feței
    low = near[((near - c) @ chin > 0.03) & ((near - c) @ chin < 0.075)]
    d = float(((low if len(low) else near) - c).dot(look).max())
    return c + 0.052 * chin + d * look, look


def tube(points, radius: float) -> trimesh.Trimesh:
    p = np.asarray(points, float)
    return trimesh.util.concatenate([trimesh.creation.cylinder(radius, segment=(a, b), sections=8) for a, b in zip(p, p[1:])])


class FirstAid:
    def __init__(self, stage, root: str, preview: bool = False):
        from pxr import Gf, UsdGeom  # noqa: PLC0415

        from .visuals import make_material, write_trimesh  # noqa: PLC0415

        self.stage, self._UG, self._Gf, self._write = stage, UsdGeom, Gf, write_trimesh
        UsdGeom.Xform.Define(stage, ROOT)
        self.mats = {k: make_material(stage, f"{ROOT}/Looks/{k}", v, root, preview) for k, v in LOOKS.items()}
        self.people, rng = [], np.random.default_rng(3)
        for name, pose, limit in VICTIMS:
            body = np.vstack([np.array(UsdGeom.Mesh(p).GetPointsAttr().Get()) for p in
                              stage.GetPrimAtPath(f"/World/TraceDecor/{name}").GetChildren() if p.IsA(UsdGeom.Mesh)])
            x0, x1 = body[:, 0].min() + 0.34, min(body[:, 0].max() + 0.05, limit)
            xs, ys, z = drape(body, x0, x1, rng)
            path = f"{ROOT}/{name}"
            UsdGeom.Xform.Define(stage, path)
            cuts = np.linspace(0, len(xs) - 1, STRIPS + 1).astype(int)
            strips = []
            for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
                g = write_trimesh(stage, f"{path}/folie_{k}", sheet(xs[a:b + 1], ys, z[a:b + 1]), self.mats["folie"])
                g.CreateDoubleSidedAttr(True)
                g.MakeInvisible()
                strips.append(g)
            roll = write_trimesh(stage, f"{path}/sul", trimesh.creation.cylinder(0.04, 2 * HALF, sections=16, transform=frame((0, 1, 0))),
                                 self.mats["folie"])
            op = roll.AddTranslateOp()
            roll.MakeInvisible()
            self.people.append({"path": path, "body": body, "pose": pose, "strips": strips, "roll": roll, "op": op, "shown": 0,
                                "line": [(float(xs[c]), float(ys.mean()), float(z[c].max()) + 0.04) for c in cuts], "kit": None,
                                "xy": body[:, :2].mean(0), "t": None, "mask": None, "done": False})

    def nearest(self, xy) -> int:
        return int(np.argmin([np.linalg.norm(p["xy"] - np.asarray(xy, float)) for p in self.people]))

    def prepare(self, i: int, man):
        """Scrie, ascunse, geanta, butelia, masca și furtunul, pe partea pe care va sta salvatorul (`man` = locul lui)."""
        p = self.people[i]
        if p["kit"] is not None:
            return
        mouth, look = face(p["body"], p["pose"])
        side = 1.0 if man[1] > p["xy"][1] else -1.0
        head_x = float(p["body"][:, 0].min())
        bx, by = head_x + 0.12, float(p["xy"][1]) + side * 0.62
        w, mk, cyl = self._write, trimesh.creation, trimesh.creation.cylinder
        along = frame((1, 0, 0))

        def put(m, x, y, z):
            return m.apply_translation((x, y, z))

        kit = f"{p['path']}/trusa"
        xf = self._UG.Xform.Define(self.stage, kit)
        xf.MakeInvisible()
        w(self.stage, f"{kit}/butelie", put(cyl(0.055, 0.34, sections=24, transform=along), bx, by, 0.055), self.mats["butelie"])
        w(self.stage, f"{kit}/gat", trimesh.util.concatenate([
            put(mk.icosphere(subdivisions=2, radius=0.055), bx - 0.17, by, 0.055), put(cyl(0.018, 0.07, transform=along), bx - 0.24, by, 0.055),
            put(mk.box((0.03, 0.07, 0.03)), bx - 0.27, by, 0.055)]), self.mats["verde"])
        bag = trimesh.util.concatenate([put(mk.box((0.36, 0.20, 0.20)), bx + 0.42, by + side * 0.12, 0.10)])
        w(self.stage, f"{kit}/geanta", bag, self.mats["geanta"])
        plus = [put(mk.box(s), bx + 0.42, by + side * 0.12, 0.202) for s in ((0.10, 0.03, 0.004), (0.03, 0.10, 0.006))]
        w(self.stage, f"{kit}/cruce", trimesh.util.concatenate(plus), self.mats["butelie"])

        mask = f"{p['path']}/masca"
        mf = self._UG.Xform.Define(self.stage, mask)
        mf.MakeInvisible()
        cup = mk.icosphere(subdivisions=3, radius=1.0)
        cup.apply_scale((0.040, 0.048, 0.045))
        m = frame(look)
        m[:3, 3] = mouth - 0.004 * look
        rim = mk.torus(major_radius=0.042, minor_radius=0.006)
        w(self.stage, f"{mask}/cupa", trimesh.util.concatenate([cup.apply_transform(m), rim.apply_transform(m)]), self.mats["masca"])
        a, b = mouth + 0.045 * look, np.array([bx - 0.28, by, 0.055])
        c = np.array([a[0] - 0.10, (a[1] + 2 * b[1]) / 3, 0.02])
        u = np.linspace(0, 1, 20)[:, None]
        top = a + np.array([0, side * 0.12, 0.05])
        curve = (1 - u) ** 3 * a + 3 * u * (1 - u) ** 2 * top + 3 * u**2 * (1 - u) * c + u**3 * b
        w(self.stage, f"{mask}/furtun", tube(np.maximum(curve, [-99, -99, 0.008]), 0.006), self.mats["verde"])
        p["kit"], p["mask"] = xf, mf

    def start(self, i: int):
        p = self.people[i]
        if p["t"] is None:
            p["t"] = 0.0
            p["kit"].MakeVisible()

    def update(self, dt: float) -> list[int]:
        """Întoarce victimele preluate chiar acum."""
        ready = []
        for i, p in enumerate(self.people):
            if p["t"] is None or p["done"]:
                continue
            before, p["t"] = p["t"], p["t"] + dt
            if before < MASK_AT <= p["t"]:
                p["mask"].MakeVisible()
            u = min(max((p["t"] - FOIL_AT) / FOIL_TIME, 0.0), 1.0)
            k = min(int(u * STRIPS), STRIPS)
            while p["shown"] < k:
                p["strips"][p["shown"]].MakeVisible()
                p["shown"] += 1
            if 0.0 < u < 1.0:
                p["roll"].MakeVisible()
                pos = [np.interp(u * STRIPS, range(STRIPS + 1), c) for c in zip(*p["line"])]
                p["op"].Set(self._Gf.Vec3d(*map(float, pos)))
            elif u >= 1.0:
                p["roll"].MakeInvisible()
            if p["t"] >= DONE_AT:
                p["done"] = True
                ready.append(i)
        return ready

    @property
    def busy(self) -> bool:
        return any(p["t"] is not None and not p["done"] for p in self.people)
