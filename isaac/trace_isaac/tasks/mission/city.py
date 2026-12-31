"""Cartierul din jurul blocului prăbușit: blocuri de locuințe tipice Bucureștiului, bulevard, mașini, copaci.

Doar decor (fără coliziuni): robotul lucrează în dala blocului prăbușit (`site.py`).
Fiecare clădire e construită procedural din cutii (trimesh) și scrisă în USD ca mesh-uri colorate
(`primvars:displayColor`), câte unul pe culoare, ca să rămână puține prim-uri.

Tipuri de blocuri:
  - P+4  (parter + 4 etaje, ~15 m), cu balcoane pe fațada lungă, unele închise cu geam;
  - P+10 (parter + 10 etaje, ~31 m) de-a lungul bulevardului, cu spații comerciale la parter;
  - bloc-turn P+10 (18 × 18 m);
  - tronsonul rămas în picioare al blocului prăbușit, cu capetele plăcilor rupte spre zona prăbușită.
Pe fațade: ferestre, balcoane (deschise / închise), aparate de aer condiționat, intrări de scară.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import trimesh

from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.utils import configclass

# culori (RGB 0–1)
C = {
    "asfalt": (0.16, 0.16, 0.17),
    "trotuar": (0.55, 0.54, 0.52),
    "iarba": (0.33, 0.45, 0.22),
    "fereastra": (0.17, 0.22, 0.27),
    "geam_balcon": (0.45, 0.55, 0.62),
    "tamplarie": (0.92, 0.92, 0.90),
    "beton": (0.62, 0.60, 0.57),
    "ac": (0.90, 0.90, 0.88),
    "acoperis": (0.30, 0.30, 0.31),
    "trunchi": (0.35, 0.25, 0.17),
    "coroana1": (0.22, 0.40, 0.16),
    "coroana2": (0.30, 0.47, 0.20),
    "roata": (0.08, 0.08, 0.08),
    "stalp": (0.40, 0.42, 0.44),
    "marcaj": (0.92, 0.92, 0.88),
}
FACADE = {
    "bej": (0.84, 0.78, 0.65),
    "galben": (0.90, 0.80, 0.52),
    "gri": (0.70, 0.69, 0.66),
    "albastru": (0.66, 0.72, 0.78),
    "roz": (0.86, 0.70, 0.66),
    "crem": (0.90, 0.87, 0.78),
}
CAR_COLORS = [(0.92, 0.92, 0.92), (0.65, 0.66, 0.68), (0.12, 0.18, 0.35), (0.55, 0.08, 0.08), (0.15, 0.15, 0.15),
              (0.75, 0.70, 0.55)]


def _box(size, center, yaw: float = 0.0, rpy=None) -> trimesh.Trimesh:
    tf = trimesh.transformations.euler_matrix(*(rpy if rpy is not None else (0.0, 0.0, yaw)))
    tf[:3, 3] = center
    return trimesh.creation.box(size, tf)


class _Parts:
    """Colectează mesh-uri pe culori: {nume_grup: (culoare, [mesh])}."""

    def __init__(self):
        self.groups: dict[str, tuple[tuple, list]] = {}
        self.trees: list[tuple[float, float, float]] = []  # x, y, înălțime

    def add(self, group: str, color, mesh: trimesh.Trimesh):
        self.groups.setdefault(group, (tuple(color), []))[1].append(mesh)


def _block(p: _Parts, name: str, x0, y0, length, depth, floors, facade, rng, yaw=0.0, shops=False,
           broken_end: str | None = None):
    """Bloc de locuințe: fațadele lungi sunt paralele cu axa x locală (lungime), apoi totul e rotit cu `yaw`."""
    local: dict[str, list] = defaultdict(list)
    gf, fh = 3.2, 2.75  # înălțimea parterului / a unui etaj
    H = gf + floors * fh
    local["fatada"].append(_box((length, depth, H), (length / 2, depth / 2, H / 2)))
    local["beton"].append(_box((length + 0.1, depth + 0.1, 0.6), (length / 2, depth / 2, 0.3)))  # soclu
    local["acoperis"].append(_box((length, depth, 0.6), (length / 2, depth / 2, H + 0.3)))  # aticul
    n_mod = int(length // 3.0)
    off = (length - n_mod * 3.0) / 2
    for side, y_face, sgn in (("fata", 0.0, -1), ("spate", depth, 1)):
        for i in range(n_mod):
            xm = off + 1.5 + 3.0 * i
            # parter: magazine (vitrine) pe fața dinspre bulevard sau ferestre normale
            if shops and side == "fata":
                local["fereastra"].append(_box((2.6, 0.08, 2.2), (xm, y_face + sgn * 0.04, 1.8)))
            else:
                local["fereastra"].append(_box((1.2, 0.08, 1.2), (xm, y_face + sgn * 0.04, 1.9)))
            for f in range(floors):
                zf = gf + f * fh
                balcony = side == "spate" and i % 2 == 0 or side == "fata" and i % 4 == 1
                if balcony:
                    local["beton"].append(_box((2.8, 1.2, 0.15), (xm, y_face + sgn * 0.6, zf + 0.05)))
                    if rng.random() < 0.55:  # balcon închis cu geam (foarte des în București)
                        local["tamplarie"].append(_box((2.8, 0.06, 1.0), (xm, y_face + sgn * 1.17, zf + 0.6)))
                        local["geam_balcon"].append(_box((2.7, 0.05, 1.3), (xm, y_face + sgn * 1.17, zf + 1.75)))
                        for s in (-1, 1):
                            local["tamplarie"].append(_box((0.06, 1.2, 2.4), (xm + s * 1.37, y_face + sgn * 0.6, zf + 1.25)))
                    else:
                        local["parapet"].append(_box((2.8, 0.1, 1.0), (xm, y_face + sgn * 1.15, zf + 0.6)))
                        local["fereastra"].append(_box((1.4, 0.08, 2.1), (xm, y_face + sgn * 0.04, zf + 1.15)))
                else:
                    local["tamplarie"].append(_box((1.56, 0.06, 1.56), (xm, y_face + sgn * 0.03, zf + 1.5)))
                    for s in (-1, 1):  # două canaturi
                        local["fereastra"].append(_box((0.66, 0.08, 1.4), (xm + s * 0.36, y_face + sgn * 0.04, zf + 1.5)))
                if rng.random() < 0.12:  # aparat de aer condiționat
                    local["ac"].append(_box((0.8, 0.3, 0.55), (xm + 1.0, y_face + sgn * 0.2, zf + 2.1)))
    # scări de bloc: intrare + copertină pe spate, cameră a liftului pe acoperiș
    for xs in np.arange(10.0, length - 5.0, 20.0):
        local["fereastra"].append(_box((1.6, 0.1, 2.3), (xs, depth + 0.05, 1.15)))
        local["beton"].append(_box((2.6, 1.4, 0.15), (xs, depth + 0.7, 2.7)))
        local["acoperis"].append(_box((3.0, 4.0, 2.4), (xs, depth / 2, H + 1.2)))
        # ferestrele casei scării pe fiecare palier
        for f in range(floors):
            local["fereastra"].append(_box((1.0, 0.1, 1.0), (xs, depth + 0.05, gf + f * fh + 0.4)))
    # antene și coșuri pe acoperiș
    for _ in range(int(length // 12)):
        local["stalp"].append(_box((0.08, 0.08, 2.0), (rng.uniform(2, length - 2), rng.uniform(2, depth - 2), H + 1.6)))
    # capătul rupt (tronsonul rămas al blocului prăbușit): plăci ieșite în consolă, ferestre spre interior
    if broken_end is not None:
        xe = 0.0 if broken_end == "start" else length
        s = -1 if broken_end == "start" else 1
        for f in range(floors + 1):
            zf = gf + (f - 1) * fh if f > 0 else 0.6
            L = rng.uniform(0.3, 1.8)
            droop = rng.uniform(-0.25, 0.05)
            local["beton"].append(_box((L, depth * rng.uniform(0.5, 1.0), 0.2), (xe + s * L / 2, depth / 2, zf + 0.1),
                                       rpy=(0.0, s * droop, 0.0)))
        local["beton"].append(_box((0.4, depth, H), (xe + s * 0.2, depth / 2, H / 2)))  # peretele interior expus
    tf = trimesh.transformations.euler_matrix(0.0, 0.0, yaw)
    tf[:3, 3] = (x0, y0, 0.0)
    for grp, meshes in local.items():
        mesh = trimesh.util.concatenate(meshes)
        mesh.apply_transform(tf)
        color = facade if grp == "fatada" else (C["beton"] if grp == "parapet" else C[grp])
        if grp == "parapet":
            color = tuple(min(1.0, c * 1.05) for c in facade)
        p.add(f"{name}_{grp}", color, mesh)


def _prism(profile, w0, w1=None) -> trimesh.Trimesh:
    """Profil lateral convex (x, z) întins pe lățime: jumătate din lățime `w0` jos și `w1` sus."""
    pts = np.array(profile, float)
    z0, z1 = pts[:, 1].min(), pts[:, 1].max()
    w = w0 + ((w1 if w1 is not None else w0) - w0) * (pts[:, 1] - z0) / (z1 - z0)
    return trimesh.Trimesh(np.vstack([np.c_[pts[:, 0], s * w, pts[:, 1]] for s in (-1, 1)])).convex_hull


def _car(p: _Parts, x, y, yaw, color, rng, idx):
    tf = trimesh.transformations.euler_matrix(0.0, 0.0, yaw)
    tf[:3, 3] = (x, y, 0.0)

    def add(group, col, *meshes):
        m = trimesh.util.concatenate(meshes)
        m.apply_transform(tf)
        p.add(group, col, m)

    add(f"masina_{idx}", color,
        _prism([(-2.05, 0.30), (2.08, 0.30), (2.15, 0.55), (2.02, 0.74), (0.95, 0.92), (-2.0, 0.92), (-2.12, 0.6)], 0.86, 0.80),
        _prism([(-1.35, 1.36), (0.05, 1.36), (-0.1, 1.42), (-1.2, 1.42)], 0.60, 0.56))  # caroserie, plafon
    add("geam_auto", C["fereastra"], _prism([(-1.85, 0.91), (1.0, 0.91), (0.08, 1.37), (-1.36, 1.37)], 0.78, 0.60))
    add("faruri", (0.95, 0.95, 0.90), _box((0.08, 0.35, 0.13), (2.08, 0.58, 0.64)), _box((0.08, 0.35, 0.13), (2.08, -0.58, 0.64)))
    add("stopuri", (0.55, 0.03, 0.03), _box((0.08, 0.3, 0.14), (-2.06, 0.6, 0.72)), _box((0.08, 0.3, 0.14), (-2.06, -0.6, 0.72)))
    add("plastic_negru", C["roata"], _box((4.26, 1.6, 0.14), (0.0, 0, 0.30)))
    for dx in (-1.35, 1.35):
        for dy in (-0.8, 0.8):
            w = trimesh.creation.cylinder(radius=0.32, height=0.22, sections=12)
            w.apply_transform(trimesh.transformations.euler_matrix(np.pi / 2, 0, 0))
            w.apply_translation((dx, dy, 0.32))
            w.apply_transform(tf)
            p.add("roti", C["roata"], w)


def _wheels(p: _Parts, x, y, xs, half, r):
    for dx in xs:
        for dy in (-half, half):
            w = trimesh.creation.cylinder(radius=r, height=0.3, sections=20)
            w.apply_transform(trimesh.transformations.euler_matrix(np.pi / 2, 0, 0))
            w.apply_translation((x + dx, y + dy, r))
            p.add("roti", C["roata"], w)


def _fire_engine(p: _Parts, x, y):
    red, white, metal = (0.62, 0.03, 0.03), (0.92, 0.92, 0.90), (0.62, 0.64, 0.66)

    def b(group, col, size, c):
        p.add(group, col, _box(size, (x + c[0], y + c[1], c[2])))

    b("autospeciala", red, (5.7, 2.4, 2.1), (-1.35, 0, 1.75))
    cab = _prism([(1.55, 0.6), (4.2, 0.6), (4.25, 1.5), (3.95, 2.75), (1.55, 2.75)], 1.2, 1.12)
    cab.apply_translation((x, y, 0))
    p.add("autospeciala", red, cab)
    b("autospeciala_banda", white, (5.74, 2.44, 0.28), (-1.35, 0, 1.15))
    for s in (-1, 1):  # rulouri, geamuri, girofaruri, scara de pe acoperiș
        for k in range(3):
            b("rulouri", metal, (1.45, 0.06, 1.15), (-3.2 + 1.8 * k, s * 1.2, 2.05))
        b("geam_auto", C["fereastra"], (0.95, 0.06, 0.75), (2.15, s * 1.15, 2.15))
        b("geam_auto", C["fereastra"], (0.75, 0.06, 0.75), (3.3, s * 1.15, 2.15))
        b("girofar", (0.05, 0.15, 0.95), (0.35, 0.55, 0.2), (3.4, s * 0.7, 2.87))
        b("rulouri", metal, (6.2, 0.07, 0.12), (-0.6, s * 0.3, 3.05))
    for k in range(16):
        b("rulouri", metal, (0.05, 0.6, 0.05), (-3.5 + 0.39 * k, 0, 3.05))
    b("geam_auto", C["fereastra"], (0.06, 2.0, 0.85), (4.13, 0, 2.05))
    b("plastic_negru", C["roata"], (0.25, 2.4, 0.4), (4.25, 0, 0.7))
    b("plastic_negru", C["roata"], (7.9, 2.0, 0.35), (-0.1, 0, 0.62))
    _wheels(p, x, y, (-2.6, 2.9), 1.05, 0.5)


def _ambulance(p: _Parts, x, y):
    yellow, orange = (0.93, 0.90, 0.80), (0.90, 0.25, 0.04)
    body = _prism([(-2.8, 0.45), (1.6, 0.45), (1.6, 2.65), (-2.8, 2.65)], 1.02, 0.96)
    nose = _prism([(1.55, 0.45), (2.95, 0.45), (3.0, 1.0), (2.75, 1.3), (1.9, 2.4), (1.55, 2.5)], 1.0, 0.9)
    for m in (body, nose):
        m.apply_translation((x, y, 0))
        p.add("ambulanta", yellow, m)
    for s in (-1, 1):
        p.add("ambulanta_banda", orange, _box((4.4, 0.04, 0.32), (x - 0.6, y + s * 1.02, 1.15)))
        p.add("geam_auto", C["fereastra"], _box((0.85, 0.05, 0.6), (x + 1.55, y + s * 0.99, 1.85)))
        p.add("ambulanta_banda", orange, _box((0.7, 0.05, 0.2), (x - 1.2, y + s * 1.0, 1.95)))  # crucea
        p.add("ambulanta_banda", orange, _box((0.2, 0.05, 0.7), (x - 1.2, y + s * 1.0, 1.95)))
        p.add("girofar", (0.05, 0.15, 0.95), _box((0.3, 0.5, 0.16), (x + 1.3, y + s * 0.6, 2.72)))
    glass = _prism([(1.95, 2.36), (2.0, 2.4), (2.8, 1.34), (2.74, 1.30)], 0.85, 0.80)
    glass.apply_translation((x, y, 0))
    p.add("geam_auto", C["fereastra"], glass)
    p.add("plastic_negru", C["roata"], _box((5.7, 1.8, 0.3), (x + 0.1, y, 0.45)))
    _wheels(p, x, y, (-1.8, 2.1), 0.85, 0.36)


def _tree(p: _Parts, x, y, rng):
    h = rng.uniform(2.5, 4.0)
    t = trimesh.creation.cylinder(radius=0.15, height=h, sections=8)
    t.apply_translation((x, y, h / 2))
    p.add("copac_trunchi", C["trunchi"], t)
    r = rng.uniform(1.6, 2.6)
    c = trimesh.creation.icosphere(subdivisions=1, radius=r)
    c.apply_scale((1.0, 1.0, rng.uniform(1.0, 1.4)))
    c.apply_translation((x, y, h + r * 0.8))
    p.trees.append((float(x), float(y), h + 2.3 * r))
    p.add("copac_coroana1" if rng.random() < 0.5 else "copac_coroana2", C["coroana1"] if rng.random() < 0.5 else C["coroana2"], c)


def _city(cfg: BucharestDistrictCfg) -> _Parts:
    rng = np.random.default_rng(cfg.seed)
    p = _Parts()
    # --- sol: iarbă, bulevard (2 × 2 benzi), stradă laterală, trotuare, parcare
    p.add("iarba", C["iarba"], _box((400.0, 400.0, 0.1), (0.0, 0.0, -0.06)))
    p.add("asfalt", C["asfalt"], _box((300.0, 14.0, 0.05), (0.0, -24.0, -0.025)))  # bulevard y ∈ [-31, -17]
    p.add("asfalt", C["asfalt"], _box((8.0, 200.0, 0.05), (-34.0, 70.0, -0.025)))  # stradă x ∈ [-38, -30]
    p.add("asfalt", C["asfalt"], _box((60.0, 6.0, 0.05), (-4.0, 40.0, -0.025)))  # alee în spatele blocurilor
    p.add("trotuar", C["trotuar"], _box((300.0, 3.0, 0.14), (0.0, -32.5, 0.07)))  # trotuarul de pe partea cealaltă
    for x0, x1 in ((-150.0, -23.0), (23.0, 150.0)):  # trotuarul dinspre bloc (dala blocului prăbușit are trotuarul ei)
        p.add("trotuar", C["trotuar"], _box((x1 - x0, 3.0, 0.14), ((x0 + x1) / 2, -15.5, 0.07)))
    p.add("trotuar", C["trotuar"], _box((3.0, 200.0, 0.14), (-28.5, 85.0, 0.07)))
    for x in np.arange(-140.0, 140.0, 6.0):  # marcaj axial al bulevardului
        p.add("marcaj", C["marcaj"], _box((3.0, 0.15, 0.01), (x, -24.0, 0.006)))
    # --- blocuri
    _block(p, "tronson_ramas", 14.0, -6.0, 24.0, 12.0, 4, FACADE["bej"], rng, broken_end="start")
    _block(p, "bloc_bulevard", -70.0, -52.0, 96.0, 13.0, 10, FACADE["albastru"], rng, shops=True)
    _block(p, "bloc_nord", -26.0, 22.0, 40.0, 12.0, 4, FACADE["galben"], rng)
    _block(p, "bloc_vest", -50.0, -10.0, 54.0, 12.0, 4, FACADE["gri"], rng, yaw=np.pi / 2)
    _block(p, "turn", 30.0, 24.0, 18.0, 18.0, 10, FACADE["roz"], rng)
    _block(p, "bloc_est", 62.0, -12.0, 42.0, 12.0, 8, FACADE["crem"], rng, yaw=np.pi / 2)
    _block(p, "bloc_bulevard_est", 40.0, -52.0, 54.0, 13.0, 10, FACADE["bej"], rng, shops=True)
    # --- mașini parcate (pe marginea bulevardului și pe strada laterală) + intervenția: pompieri, ambulanță
    k = 0
    for x in np.arange(-100.0, 100.0, 7.5):
        if rng.random() < 0.6 and not -26 < x < 26:
            _car(p, x + rng.uniform(-0.5, 0.5), -18.3, 0.0, CAR_COLORS[rng.integers(len(CAR_COLORS))], rng, k)
            k += 1
    for y in np.arange(-10.0, 100.0, 6.0):
        if rng.random() < 0.55:
            _car(p, -31.2, y, np.pi / 2, CAR_COLORS[rng.integers(len(CAR_COLORS))], rng, k)
            k += 1
    _fire_engine(p, -12.0, -20.0)
    _ambulance(p, 6.0, -20.0)
    # --- copaci (aliniament pe bulevard, în curți) și stâlpi de iluminat
    for x in np.arange(-110.0, 110.0, 12.0):
        if not -24 < x < 24:
            _tree(p, x + rng.uniform(-1, 1), -33.0, rng)
    for x, y in ((-24, 16), (-14, 18), (-2, 18), (12, 17), (22, 14), (-40, 6), (-42, 18), (45, 8), (68, 30),
                 (-20, 48), (-5, 50), (15, 48), (40, 50), (-44, -14), (30, 10)):
        _tree(p, x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), rng)
    for x in np.arange(-100.0, 100.0, 25.0):
        p.add("stalpi", C["stalp"], _box((0.18, 0.18, 8.0), (x, -16.0, 4.0)))
        p.add("stalpi", C["stalp"], _box((0.12, 2.0, 0.12), (x, -17.0, 8.0)))
    return p


def city_parts(cfg: BucharestDistrictCfg) -> dict[str, tuple[tuple, trimesh.Trimesh]]:
    return {name: (color, trimesh.util.concatenate(meshes)) for name, (color, meshes) in _city(cfg).groups.items()}


# aspectul fiecărui grup: materialul din visuals.MATERIALS, sau (rugozitate, metalic) cu culoarea lui
_TEXTURED = {"fatada": "tencuiala", "parapet": "tencuiala", "beton": "beton", "acoperis": "beton_inchis", "asfalt": "asfalt",
             "trotuar": "beton_inchis", "iarba": "iarba"}
_GLOSS = {"fereastra": (0.08, 0.0), "geam_balcon": (0.12, 0.0), "geam_auto": (0.06, 0.0), "masina": (0.22, 0.35),
          "autospeciala": (0.25, 0.1), "ambulanta": (0.3, 0.0), "rulouri": (0.35, 0.8), "stalp": (0.4, 0.6),
          "faruri": (0.1, 0.2), "stopuri": (0.2, 0.0), "girofar": (0.15, 0.0), "roti": (0.85, 0.0)}


def _spec(name: str, color) -> dict:
    from .visuals import MATERIALS  # noqa: PLC0415

    for key, mat in _TEXTURED.items():
        if name.endswith(key):
            spec = dict(MATERIALS[mat])
            return {**spec, "tint": tuple(color), "tile": 2.5} if mat == "tencuiala" else spec
    for key, (rough, metal) in _GLOSS.items():
        if name.startswith(key) or name.endswith(key):
            return {"color": color, "rough": rough, "metal": metal}
    return {"color": color, "rough": 0.7}


def spawn_realistic_city(stage, prim_path: str, cfg, root: str | None = None, local=None, preview: bool = False,
                         tree_radius: float = 48.0):
    """Cartierul cu texturi. Se adaugă după pornirea fizicii (din `viewer.py`), doar din mesh-uri simple.

    Copacii din raza `tree_radius` sunt modele NVIDIA; ceilalți rămân cei simpli."""
    from pxr import UsdGeom  # noqa: PLC0415

    from . import visuals  # noqa: PLC0415

    if root is None:
        from isaaclab.utils.assets import retrieve_file_path  # noqa: PLC0415

        root, local = visuals.assets_root(), retrieve_file_path
    UsdGeom.Xform.Define(stage, prim_path)
    parts = _city(cfg)
    near = [np.hypot(x, y) < tree_radius for x, y, _ in parts.trees]
    for name, (color, meshes) in parts.groups.items():
        if name.startswith("copac_"):  # doar copacii îndepărtați
            meshes = [m for m in meshes if np.hypot(*m.bounds.mean(0)[:2]) >= tree_radius]
            if not meshes:
                continue
        spec = _spec(name, color)
        mat = visuals.make_material(stage, f"{prim_path}/Looks/{name}", spec, root, preview, local)
        visuals.write_trimesh(stage, f"{prim_path}/{name}", trimesh.util.concatenate(meshes), mat, spec.get("tile", 1.0))
    # --- copacii apropiați
    src = f"{root}/{visuals.TREES}/Red_Ash.usd"
    rng = np.random.default_rng(cfg.seed)
    model = visuals.tree_model(local(src) if local else src, rng)
    h0 = max(tri[..., 2].max() for tri, _ in model.values())
    mats = {k: visuals.make_material(stage, f"{prim_path}/Looks/{k}", visuals.MATERIALS[k], root, preview, local)
            for k in model}
    for i, (x, y, h) in enumerate(parts.trees):
        if not near[i]:
            continue
        a = rng.uniform(0, 2 * np.pi)
        r = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]) * h / h0
        for k, (tri, uv) in model.items():
            n = len(tri)
            visuals.write_mesh(stage, f"{prim_path}/copac_{i}_{k}", tri.reshape(-1, 3) @ r + (x, y, 0.0), np.full(n, 3),
                               np.arange(3 * n), uv, mats[k])


def spawn_city(prim_path: str, cfg: BucharestDistrictCfg, translation=None, orientation=None, **kwargs):
    """Scrie cartierul în scena USD: câte un `UsdGeom.Mesh` colorat pentru fiecare grup."""
    from pxr import Gf, UsdGeom, Vt  # noqa: PLC0415

    from isaaclab.sim.utils.stage import get_current_stage  # noqa: PLC0415

    stage = get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    for name, (color, mesh) in city_parts(cfg).items():
        geom = UsdGeom.Mesh.Define(stage, f"{prim_path}/{name}")
        geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
        geom.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
        geom.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(mesh.faces, dtype=np.int32).flatten().tolist()))
        geom.CreateSubdivisionSchemeAttr("none")
        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return root.GetPrim()


@configclass
class BucharestDistrictCfg(SpawnerCfg):
    func: object = spawn_city
    seed: int = 1977
