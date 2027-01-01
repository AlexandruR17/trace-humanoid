"""Aspectul realist al blocului prăbușit: plăci rupte cu armătură, ziduri sparte, moloz, mobilier, oameni.

Totul e doar vizual. Robotul calcă și se lovește de piesele simple din `site.py`, neschimbate, iar scanerele văd tot
acele piese; aici fiecare piesă primește o „haină” care rămâne în interiorul ei. Așa, comportamentul robotului nu depinde
de decor. Texturile, mobila și oamenii sunt asset-uri NVIDIA, citite de pe serverul lor (nu sunt în repo).
"""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import PureWindowsPath

import numpy as np
import trimesh

from . import people
from .site import site_parts

MAT = "NVIDIA/Materials/Base"
RES = "NVIDIA/Assets/ArchVis/Residential"
TREES = "NVIDIA/Assets/Vegetation/Trees"
_TREE_TEX = f"{TREES}/materials/textures"


def _tex(folder: str, name: str, normal: str = "N", orm: bool = True) -> dict:
    p = f"{MAT}/{folder}/{name}/{name}"
    return {"base": f"{p}_BaseColor.png", "normal": f"{p}_{normal}.png", **({"orm": f"{p}_ORM.png"} if orm else {})}


_CONC, _BRICK = _tex("Masonry", "Concrete_Rough"), _tex("Masonry", "Brick_Wall_Red")
_STUCCO, _DIRT = _tex("Masonry", "Stucco", "Normal"), _tex("Natural", "Dirt", "Normal")
# nume: texturi, cât acoperă o repetare [m], nuanță, sau doar culoare + rugozitate + metalic
MATERIALS = {
    "beton": dict(tex=_CONC, tile=1.6, tint=(0.80, 0.78, 0.74)),
    "beton_inchis": dict(tex=_CONC, tile=1.5, tint=(0.58, 0.56, 0.53)),
    "beton_praf": dict(tex=_CONC, tile=1.2, tint=(0.80, 0.76, 0.69)),
    "caramida": dict(tex=_BRICK, tile=1.6, tint=(0.80, 0.72, 0.66)),
    "tencuiala": dict(tex=_STUCCO, tile=1.5, tint=(0.60, 0.56, 0.47)),
    "zugraveala": dict(tex=_tex("Wall_Board", "Plaster"), tile=2.0, tint=(0.98, 0.93, 0.74)),
    "parchet": dict(tex=_tex("Wood", "Parquet_Floor"), tile=1.6, tint=(0.52, 0.49, 0.46)),
    "pamant": dict(tex=_DIRT, tile=2.5, tint=(1.25, 1.25, 1.25)),
    "pietris": dict(tex=_tex("Stone", "Gravel"), tile=1.5, tint=(0.95, 0.92, 0.86)),
    "asfalt": dict(tex=_tex("Natural", "Asphalt"), tile=3.0, tint=(0.62, 0.62, 0.64)),
    "praf": dict(tex=_CONC, tile=1.8, tint=(0.62, 0.58, 0.51)),
    "iarba": dict(tex=_tex("Natural", "Grass_Countryside", "Normal"), tile=2.5, tint=(1.1, 1.1, 1.0)),
    "armatura": dict(color=(0.23, 0.12, 0.07), rough=0.75, metal=0.6),
    "scoarta": dict(tex={"base": f"{_TREE_TEX}/tree_bark_03_diff_2k.png", "normal": f"{_TREE_TEX}/tree_bark_03_nor_2k.png"},
                    rough=0.9),
    "frunze": dict(tex={"base": f"{_TREE_TEX}/ashleaves1_basecolor.png", "normal": f"{_TREE_TEX}/ashleaves1_normal.png"},
                   rough=0.6),
    "lemn": dict(tex=_tex("Wood", "Oak"), tile=1.0, tint=(0.75, 0.68, 0.60)),
    "calorifer": dict(color=(0.86, 0.84, 0.78), rough=0.35, metal=0.0),
    "geam": dict(color=(0.05, 0.07, 0.09), rough=0.08, metal=0.0),
}


# ---------------------------------------------------------------------------------------------- geometrie
def chunk(size, center, rpy, rng, sharp: float = 0.35) -> trimesh.Trimesh:
    """Bucată spartă, neregulată, în interiorul cutiei `size`. `sharp`: 0 = cutie, 1 = foarte neregulată."""
    p = rng.uniform(-1, 1, (15, 3))
    ax = rng.integers(0, 3, 15)
    p[np.arange(15), ax] = np.sign(p[np.arange(15), ax])  # punctele stau pe fețele cutiei: suprafețe plate, muchii rupte
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    corners *= 1 - rng.uniform(0, sharp, (8, 3)) * (rng.random((8, 3)) < 0.75)
    m = trimesh.Trimesh(np.vstack([p, corners]) * np.asarray(size) / 2).convex_hull
    tf = trimesh.transformations.euler_matrix(*rpy)
    tf[:3, 3] = center
    m.apply_transform(tf)
    return m


def _obb(mesh: trimesh.Trimesh):
    """Dimensiunile și transformarea unei cutii făcute cu `site.box` (vârfurile păstrează ordinea din trimesh)."""
    v = np.asarray(mesh.vertices)
    c = v.mean(0)
    o = trimesh.creation.box((1, 1, 1)).vertices
    m = np.linalg.lstsq(o, v - c, rcond=None)[0]  # rânduri = axele înmulțite cu dimensiunile
    size = np.linalg.norm(m, axis=1)
    tf = np.eye(4)
    tf[:3, :3], tf[:3, 3] = (m / size[:, None]).T, c
    return size, tf


def broken_slab(size, tf, rng) -> tuple[trimesh.Trimesh, list[trimesh.Trimesh]]:
    """Placă de beton cu marginea ruptă neregulat (în interiorul cutiei) și armături care ies din ruptură."""
    sx, sy, sz = size
    per = []  # punctele de pe contur, la ~0.18 m, cu normala spre interior
    for p, q in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):
        a, b = np.array(p) * (sx / 2, sy / 2), np.array(q) * (sx / 2, sy / 2)
        n = max(2, int(np.linalg.norm(b - a) / 0.18))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        d = (b - a) / np.linalg.norm(b - a)
        per.append(np.hstack([a + t * (b - a), np.repeat([[-d[1], d[0]]], n, 0)]))
    per = np.vstack(per)
    n = len(per)
    k = np.arange(n)
    wave = 0.05 * (1 + np.sin(k * 0.55 + rng.uniform(0, 6)) * np.sin(k * 0.21 + rng.uniform(0, 6)))
    zs = np.array([-0.5, -0.22, 0.12, 0.5]) * sz
    rings = []
    for z in zs:
        inset = np.clip(wave + rng.uniform(0, 0.07, n), 0.0, 0.2)[:, None]
        rings.append(np.hstack([per[:, :2] + inset * per[:, 2:], np.full((n, 1), z)]))
    v = np.vstack(rings + [[[0, 0, zs[0]]], [[0, 0, zs[-1]]]])
    f, j = [], np.roll(k, -1)
    for r in range(len(zs) - 1):
        a, b = r * n, (r + 1) * n
        f += [np.c_[a + k, a + j, b + j], np.c_[a + k, b + j, b + k]]
    f += [np.c_[np.full(n, len(v) - 2), j, k], np.c_[np.full(n, len(v) - 1), (len(zs) - 1) * n + k, (len(zs) - 1) * n + j]]
    slab = trimesh.Trimesh(v, np.vstack(f), process=False)
    slab.apply_transform(tf)
    bars = []
    for i in range(0, n, 2):
        if rng.random() < 0.55:
            length = rng.uniform(0.12, 0.55)
            p, out = np.append(per[i, :2] + 0.12 * per[i, 2:], rng.choice([-0.05, 0.28]) * sz), -np.append(per[i, 2:], 0)
            side = np.array([-out[1], out[0], 0])
            q = p + out * (0.14 + 0.5 * length)
            e = q + out * 0.5 * length + side * rng.uniform(-0.12, 0.12) + np.array([0, 0, rng.uniform(-0.02, 0.22)])
            for a, b in ((p, q), (q, e)):
                bar = trimesh.creation.cylinder(radius=0.007, segment=(a, b), sections=6)
                bar.apply_transform(tf)
                bars.append(bar)
    return slab, bars


def rubble_block(size, tf, rng, out: dict, key):
    """Zid prăbușit: rânduri de bucăți sparte (beton, cărămidă, tencuială) în volumul cutiei, cu un miez în spate."""
    sx, sy, sz = size
    out[("beton_inchis", key)].append(trimesh.creation.box((sx * 0.97, max(sy - 0.34, 0.05), sz * 0.99), tf))
    main = rng.choice(["beton", "beton_inchis", "beton_praf", "caramida"], p=[0.3, 0.2, 0.3, 0.2])  # din ce e mai ales
    for face in (-1, 1):
        z = 0.0
        while z < sz - 0.06:
            h = min(rng.uniform(0.10, 0.38), sz - z)
            x = 0.0
            while x < sx - 0.05:
                w = min(rng.uniform(0.12, 0.75), sx - x)
                d = min(rng.uniform(0.16, 0.32), sy / 2)
                back = rng.uniform(0.0, 0.08)  # unele bucăți stau mai în spate, niciuna nu iese din cutie
                c = (x + w / 2 - sx / 2, face * (sy / 2 - d / 2 - back), z + h / 2 - sz / 2)
                m = chunk((w * 1.12, d, h * 1.18), c, (0, rng.uniform(-0.16, 0.16), 0), rng, 0.5)
                m.apply_transform(tf)
                m.vertices[:, 2] = np.clip(m.vertices[:, 2], 0.0, tf[2, 3] + sz / 2 + 0.01)
                other = rng.choice(["beton", "beton_inchis", "beton_praf", "caramida", "tencuiala"],
                                   p=[0.28, 0.2, 0.28, 0.14, 0.1])
                out[(main if rng.random() < 0.6 else other, key)].append(m)
                x += w
            z += h


def dressed_site(cfg, cut_y: float = -1.55, cut_z: float = 0.6) -> dict[tuple[str, bool], trimesh.Trimesh]:
    """Haina fiecărei piese: {(material, apare_doar_în_blocul_întreg): mesh}."""
    rng = np.random.default_rng(cfg.seed + 1)
    out: dict = defaultdict(list)
    (fx0, fx1), (fy0, fy1), cw = cfg.footprint_x, cfg.footprint_y, cfg.corridor_half_width
    for kind, mesh in site_parts(cfg):
        full_only = not (mesh.bounds[1][1] > cut_y and mesh.bounds[0][2] < cut_z)
        size, tf = _obb(mesh)
        if kind == "placa":
            slab, bars = broken_slab(size, tf, rng)
            out[(rng.choice(["beton", "beton_inchis", "beton_praf"]), full_only)].append(slab)
            out[("armatura", full_only)] += bars
        elif kind in ("zid", "umplutura"):
            rubble_block(size, tf, rng, out, full_only)
            if kind == "umplutura":  # se vede și din față
                rubble_block(size[[1, 0, 2]], tf @ trimesh.transformations.euler_matrix(0, 0, np.pi / 2), rng, out,
                             full_only)
        elif kind == "perete":
            out[("zugraveala", full_only)].append(mesh)
        elif kind == "calorifer":  # elemenți verticali, în volumul cutiei
            for i in range(12):
                fin = trimesh.creation.box((size[0], 0.062, size[2]))
                fin.apply_translation((0, (i - 5.5) * size[1] / 12, 0))
                out[("calorifer", full_only)].append(fin.apply_transform(tf))
            for z in (-0.22, 0.22):
                bar = trimesh.creation.box((0.05, size[1] * 0.99, 0.05))
                bar.apply_translation((0, 0, z))
                out[("calorifer", full_only)].append(bar.apply_transform(tf))
        elif kind == "strivit":
            out[(rng.choice(["caramida", "tencuiala"]), full_only)].append(mesh)
        elif kind in ("moloz", "sfaramatura"):
            m = chunk(size, (0, 0, 0), (0, 0, 0), rng, 0.7 if kind == "moloz" else 0.35)
            m.apply_transform(tf)
            out[(rng.choice(["beton", "beton_praf", "caramida"], p=[0.4, 0.3, 0.3]), full_only)].append(m)
    # --- solul: curtea (pământ), fâșia cu praf și pietriș din jurul blocului, betonul de sub plăci, parchetul camerei
    sx, sy = cfg.size[0] / 2 + 1, cfg.size[1] / 2 + 1
    rx0, rh, rx1 = cfg.room_x[0], cfg.room_half_width, cfg.room2_x[1]

    def ground(mat, x0, x1, y0, y1):
        if x1 > x0 and y1 > y0:
            b = trimesh.creation.box((x1 - x0, y1 - y0, 0.02))
            b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, -0.01))
            out[(mat, False)].append(b)

    gx0, gx1, gy = fx0 - 3.5, fx1 + 2.0, fy1 + 3.0
    ground("asfalt", -sx, gx0, -sy, sy)
    ground("asfalt", gx1, sx, -sy, sy)
    ground("pamant", gx0, gx1, gy, sy)
    ground("pamant", gx0, gx1, -sy, -gy)
    ground("pietris", gx0, fx0, -gy, gy)
    ground("pietris", fx1, gx1, -gy, gy)
    ground("pietris", fx0, fx1, fy1, gy)
    ground("pietris", fx0, fx1, -gy, fy0)
    ground("beton_inchis", fx0, rx0, fy0, fy1)
    ground("beton_inchis", rx1, fx1, fy0, fy1)
    ground("beton_inchis", rx0, rx1, rh, fy1)
    ground("beton_inchis", rx0, rx1, fy0, -rh)
    ground("parchet", rx0, rx1, -rh, rh)

    # --- moloz mărunt (doar vizual): cel înalt stă lângă ziduri, pe traseu rămân doar pietricele sub 1.5 cm
    def scatter(n, xr, yr, lo, hi):
        for _ in range(n):
            s = rng.uniform(lo, hi) * rng.uniform(0.6, 1.3, 3)
            s[2] = min(s[2], hi)
            tilt = rng.uniform(-0.5, 0.5, 2) * (hi > 0.02)
            out[(rng.choice(["beton", "beton_praf", "caramida"], p=[0.35, 0.35, 0.3]), False)].append(
                chunk(s, (rng.uniform(*xr), rng.uniform(*yr), s[2] * 0.35), (*tilt, rng.uniform(0, 6.3)), rng, 0.7))

    for s in (-1, 1):
        scatter(170, (fx0, rx0), sorted((s * (cw - 0.12), s * (cw + 0.1))), 0.03, 0.11)
        scatter(60, (rx0, cfg.room_x[1]), sorted((s * (rh - 0.45), s * (rh - 0.05))), 0.02, 0.09)
        scatter(330, (fx0 - 3.2, fx0 + 0.2), sorted((s * (cw + 0.5), s * (fy1 + 2.0))), 0.05, 0.28)
        scatter(260, (fx0, fx1), sorted((s * fy1, s * (fy1 + 2.8))), 0.05, 0.28)
    scatter(500, (fx0 - 3.0, cfg.room_x[1]), (-cw, cw), 0.006, 0.013)
    # spărtura dintre camere: zidărie ruptă pe margini și moloz la baza lor; mijlocul rămâne liber
    for y, s in ((cfg.gap_y[0], 1), (cfg.gap_y[1], -1)):
        for z in np.arange(0.12, cfg.room_height, 0.22):
            d = rng.uniform(0.04, 0.16)
            out[("caramida", False)].append(
                chunk((0.23, 0.24, 0.24), (cfg.room_x[1] + 0.125, y + s * (d - 0.12), z), (0, 0, 0), rng, 0.4))
        scatter(45, (cfg.room_x[1] - 0.5, cfg.room2_x[0] + 0.5), sorted((y - s * 0.45, y + s * 0.12)), 0.03, 0.16)
    for s in (-1, 1):
        scatter(40, cfg.room2_x, sorted((s * (rh - 0.45), s * (rh - 0.05))), 0.02, 0.09)
    # praf de beton pe jos: pete neregulate, la 1–2 mm deasupra podelei
    w = cw
    for k in range(45):
        x = rng.uniform(fx0 + 0.3, rx0 - 0.8)
        y = rng.choice([-1, 1]) * w * rng.uniform(0.35, 0.9)
        a = np.linspace(0, 2 * np.pi, 22, endpoint=False)
        r = rng.uniform(0.12, 0.5) * (1 + 0.3 * np.sin(3 * a + k) + rng.uniform(-0.22, 0.22, 22))
        v = np.c_[x + 1.5 * r * np.cos(a), np.clip(y + r * np.sin(a), -w, w), np.full(22, 0.001 + 0.00002 * k)]
        v = np.vstack([v, [x, y, v[0, 2]]])
        i = np.arange(22)
        out[("praf", False)].append(trimesh.Trimesh(v, np.c_[np.full(22, 22), i, np.roll(i, -1)], process=False))
    # --- pereții camerei: plintă, ușă căzută, zone cu tencuiala căzută, o bucată de tavan peste picioarele victimei
    for y in (-rh, rh):
        b = trimesh.creation.box((cfg.room_x[1] - rx0, 0.02, 0.09))
        b.apply_translation(((rx0 + cfg.room_x[1]) / 2, y * 0.996, 0.045))
        out[("lemn", False)].append(b)
        for _ in range(5):
            w, h = rng.uniform(0.4, 1.3), rng.uniform(0.3, 0.9)
            m = chunk((w, 0.02, h), (rng.uniform(rx0 + 0.8, cfg.room_x[1] - 0.8), y * 0.999, rng.uniform(0.5, 1.9)),
                      (0, 0, 0), rng, 0.6)
            out[("caramida", False)].append(m)
    vx, vy, _ = cfg.victim_pos
    slab, bars = broken_slab(np.array([1.15, 1.0, 0.13]), trimesh.transformations.compose_matrix(
        angles=(0.08, 0.36, 0.22), translate=(vx + 1.05, vy + 0.05, 0.33)), rng)
    out[("beton_praf", False)].append(slab)
    out[("armatura", False)] += [b for b in bars if b.bounds[0][0] > vx + 1.3]  # nu spre victimă
    for dx, dy, s in ((1.45, 0.3, 0.42), (1.5, -0.25, 0.36), (1.0, 0.68, 0.24), (0.9, -0.5, 0.18)):
        out[("beton", False)].append(chunk((s, s * 0.8, s * 0.7), (vx + dx, vy + dy, s * 0.33), (0, 0, dx * 9), rng, 0.35))
    return {k: trimesh.util.concatenate(v) for k, v in out.items() if v}


# mobila: (fișier, scară, rotații [grade], x, y); primele trei și biblioteca stau în locul cutiilor din site.py
FURNITURE = [
    (f"{RES}/Furniture/FurnitureSets/Crestwood/Crestwood_Loveseat.usd", 0.01, (0, 0, 8), 1.0, -1.95),
    (f"{RES}/Furniture/Chairs/Armchair.usd", 0.01, (90, 0, 25), 6.3, 1.8),
    (f"{RES}/Furniture/EndTables/Ellendale.usd", 0.01, (0, 90, 20), 2.8, 2.0),
    (f"{RES}/Furniture/Bookshelves/Fenton.usd", 0.01, (-90, 0, 7), 11.55, 1.5),
    (f"{RES}/Furniture/DiningSets/DesPeres/DesPeres_Chair.usd", 0.01, (90, 0, 65), 5.2, -2.1),
    (f"{RES}/Electronics/Televisions/TV_Wall.usd", 0.01, (0, -78, 12), 3.0, -2.0),
    (f"{RES}/Decor/Books/BookStack_01.usd", 0.01, (0, 0, 40), 7.15, 0.75),
    (f"{RES}/Decor/Books/Book_11.usd", 0.01, (0, 0, 15), 10.6, 1.0),
    (f"{RES}/Decor/Books/Book_33.usd", 0.01, (0, 0, 80), 10.75, 1.7),
    (f"{RES}/Decor/Books/Book_11.usd", 0.01, (180, 0, 130), 6.9, -2.2),
    (f"{RES}/Decor/Books/Book_33.usd", 0.01, (0, 0, -30), 2.2, -1.75),
]


def tree_model(path: str, rng, leaf_share: float = 0.14, twig_share: float = 0.35) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Frasinul NVIDIA ca triunghiuri simple: {material: (triunghiuri (F, 3, 3) în metri, uv (F*3, 2))}.

    Originalul are frunzele ca PointInstancer și ~1.6 milioane de triunghiuri. PointInstancer-ul oprea fizica la pornire,
    deci aici ramurile se copiază explicit, cu mai puține frunze, dar mai mari."""
    from pxr import Usd, UsdGeom  # noqa: PLC0415
    from scipy.sparse import coo_matrix  # noqa: PLC0415
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415

    stage = Usd.Stage.Open(path)
    cache = UsdGeom.XformCache()
    out = {"scoarta": [], "frunze": []}

    def read(prim):
        m = UsdGeom.Mesh(prim)
        pts, idx = np.array(m.GetPointsAttr().Get(), float), np.array(m.GetFaceVertexIndicesAttr().Get())
        cnt = np.array(m.GetFaceVertexCountsAttr().Get())
        st = np.array(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").ComputeFlattened())
        first = np.r_[0, np.cumsum(cnt)[:-1]]
        corners = np.vstack([np.c_[first[cnt > k + 2], first[cnt > k + 2] + k + 1, first[cnt > k + 2] + k + 2]
                             for k in range(cnt.max() - 2)])
        return pts, idx[corners], st[corners]

    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            inst = UsdGeom.PointInstancer(prim)
            proto = stage.GetPrimAtPath(inst.GetPrototypesRel().GetTargets()[0])
            pts, f, st = read(proto)
            n = len(pts)
            graph = coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 0]], np.r_[f[:, 1], f[:, 2]])), shape=(n, n))
            _, label = connected_components(graph, directed=False)  # o componentă = o frunză sau o rămurică
            leaf = "leaf" in proto.GetRelationship("material:binding").GetTargets()[0].name
            count = np.bincount(label)
            center = np.stack([np.bincount(label, pts[:, i]) for i in range(3)], 1) / count[:, None]
            big = np.bincount(label[f[:, 0]], minlength=len(count))
            world = np.array(cache.GetLocalToWorldTransform(prim))
            for mat in inst.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default()):
                if leaf:
                    keep = rng.random(len(count)) < leaf_share
                    v = center[label] + 2.4 * (pts - center[label])
                else:  # ramurile groase rămân toate
                    keep = (rng.random(len(count)) < twig_share) | (big >= np.quantile(big, 0.9))
                    v = pts
                sel = keep[label[f[:, 0]]]
                m = np.array(mat) @ world
                out["frunze" if leaf else "scoarta"].append(((v @ m[:3, :3] + m[3, :3])[f[sel]], st[sel]))
        elif prim.IsA(UsdGeom.Mesh) and not prim.GetParent().IsA(UsdGeom.PointInstancer):
            pts, f, st = read(prim)
            m = np.array(cache.GetLocalToWorldTransform(prim))
            out["scoarta"].append(((pts @ m[:3, :3] + m[3, :3])[f], st))
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    return {k: (np.concatenate([a for a, _ in v]) * unit, np.concatenate([b for _, b in v]).reshape(-1, 2))
            for k, v in out.items()}


# ---------------------------------------------------------------------------------------------- scrierea în USD
def assets_root() -> str:
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: PLC0415

    return ISAAC_NUCLEUS_DIR.rstrip("/").rpartition("/")[0]


def box_uv(tri: np.ndarray, tile: float) -> np.ndarray:
    """Coordonate de textură din poziție: fiecare triunghi e proiectat pe planul lui dominant. (F, 3, 3) -> (F*3, 2)"""
    n = np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    ax = n.argmax(1)
    uv = np.where((ax == 2)[:, None, None], tri[..., [0, 1]],
                  np.where((ax == 1)[:, None, None], tri[..., [0, 2]], tri[..., [1, 2]]))
    return (uv / tile).reshape(-1, 2)


_FETCHED: dict[str, str] = {}  # texturile deja aduse: aceeași textură e cerută de zeci de materiale


def texture_path(root: str, rel: str, local=None) -> str:
    """Calea unei texturi. O cale deja absolută (Isaac Lab le rescrie așa în modelele descărcate) rămâne neschimbată;
    una relativă la `root` e adusă pe disc cu `local`, iar dacă nu se poate rămâne adresa de pe server."""
    rel = rel.replace("\\", "/")
    if "://" in rel or PureWindowsPath(rel).is_absolute() or rel.startswith("/"):
        return rel
    url = f"{root}/{rel}"
    if local is None:
        return url
    if url in _FETCHED:
        return _FETCHED[url]
    try:
        _FETCHED[url] = str(local(url)).replace("\\", "/")
        return _FETCHED[url]
    except Exception as e:  # noqa: BLE001
        print(f"[TRACE] textura {rel} nu s-a putut descărca ({type(e).__name__}); încerc direct de pe server")
        return url


def make_material(stage, path: str, spec: dict, root: str, preview: bool = False, local=None):
    """Material OmniPBR. `spec`: tex + tint sau color, rough, metal. `preview` adaugă și varianta UsdPreviewSurface."""
    from pxr import Gf, Sdf, UsdShade  # noqa: PLC0415

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset("OmniPBR.mdl", "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    T, tex = Sdf.ValueTypeNames, spec.get("tex", {})

    def asset(name, rel, space):
        inp = sh.CreateInput(name, T.Asset)
        inp.Set(Sdf.AssetPath(texture_path(root, rel, local)))
        inp.GetAttr().SetColorSpace(space)

    if tex:
        asset("diffuse_texture", tex["base"], "sRGB")
        if "normal" in tex:
            asset("normalmap_texture", tex["normal"], "raw")
        sh.CreateInput("diffuse_tint", T.Color3f).Set(Gf.Vec3f(*spec.get("tint", (1.0, 1.0, 1.0))))
        if "orm" in tex:
            asset("ORM_texture", tex["orm"], "raw")
            sh.CreateInput("enable_ORM_texture", T.Bool).Set(True)
    else:
        sh.CreateInput("diffuse_color_constant", T.Color3f).Set(Gf.Vec3f(*spec["color"]))
        sh.CreateInput("metallic_constant", T.Float).Set(float(spec.get("metal", 0.0)))
    if "glow" in spec:  # suprafață care luminează
        sh.CreateInput("enable_emission", T.Bool).Set(True)
        sh.CreateInput("emissive_color", T.Color3f).Set(Gf.Vec3f(*spec["color"]))
        sh.CreateInput("emissive_intensity", T.Float).Set(float(spec["glow"]))
    if "orm" not in tex:
        sh.CreateInput("reflection_roughness_constant", T.Float).Set(float(spec.get("rough", 0.8)))
    sh.CreateOutput("out", T.Token)
    for out in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"), mat.CreateVolumeOutput("mdl")):
        out.ConnectToSource(sh.ConnectableAPI(), "out")
    if preview:
        pv = UsdShade.Shader.Define(stage, f"{path}/Preview")
        pv.CreateIdAttr("UsdPreviewSurface")
        pv.CreateInput("roughness", T.Float).Set(float(spec.get("rough", 0.85)))
        pv.CreateInput("metallic", T.Float).Set(float(spec.get("metal", 0.0)))
        col = pv.CreateInput("diffuseColor", T.Color3f)
        if tex:
            rd = UsdShade.Shader.Define(stage, f"{path}/St")
            rd.CreateIdAttr("UsdPrimvarReader_float2")
            rd.CreateInput("varname", T.String).Set("st")
            tx = UsdShade.Shader.Define(stage, f"{path}/Tex")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", T.Asset).Set(Sdf.AssetPath(texture_path(root, tex['base'], local)))
            tx.CreateInput("wrapS", T.Token).Set("repeat")
            tx.CreateInput("wrapT", T.Token).Set("repeat")
            tx.CreateInput("scale", T.Float4).Set(Gf.Vec4f(*spec.get("tint", (1, 1, 1)), 1))
            tx.CreateInput("st", T.Float2).ConnectToSource(rd.CreateOutput("result", T.Float2))
            col.ConnectToSource(tx.CreateOutput("rgb", T.Float3))
        else:
            col.Set(Gf.Vec3f(*spec["color"]))
        if "glow" in spec:
            pv.CreateInput("emissiveColor", T.Color3f).Set(Gf.Vec3f(*spec["color"]))
        mat.CreateSurfaceOutput().ConnectToSource(pv.CreateOutput("surface", T.Token))
    return mat


def write_mesh(stage, path: str, points, counts, indices, uv, material, smooth: bool = False):
    """Mesh cu coordonate de textură pe fiecare colț de față (`uv`) și cu materialul legat."""
    from pxr import Sdf, UsdGeom, UsdShade, Vt  # noqa: PLC0415

    g = UsdGeom.Mesh.Define(stage, path)
    pts = np.ascontiguousarray(points, dtype=np.float32)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(counts, dtype=np.int32)))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(indices, dtype=np.int32)))
    g.CreateSubdivisionSchemeAttr("none")
    g.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([pts.min(0), pts.max(0)])))
    st = UsdGeom.PrimvarsAPI(g).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype=np.float32)))
    if smooth:  # normale mediate la vârfuri (oameni); restul rămâne cu fețe plane
        k = np.r_[0, np.cumsum(counts)[:-1]]
        a, b, c = (pts[np.asarray(indices)[k + i]] for i in range(3))
        fn, nrm = np.cross(b - a, c - a), np.zeros_like(pts)
        np.add.at(nrm, np.asarray(indices), np.repeat(fn, counts, 0))
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrm.astype(np.float32)))
        g.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material)
    return g


def write_trimesh(stage, path: str, mesh: trimesh.Trimesh, material, tile: float = 1.0):
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    n = len(tri)
    return write_mesh(stage, path, tri.reshape(-1, 3), np.full(n, 3), np.arange(3 * n), box_uv(tri, tile), material)


def add_asset(stage, path: str, url: str, scale: float, rpy_deg, x: float, y: float):
    """Referință la un model NVIDIA, așezat pe podea, cu centrul la (x, y)."""
    from pxr import Gf, Usd, UsdGeom  # noqa: PLC0415

    xf = UsdGeom.Xform.Define(stage, path)
    prim = stage.DefinePrim(f"{path}/model")
    prim.GetReferences().AddReference(url)
    r = np.eye(4)
    r[:3, :3] = people.euler(rpy_deg).T * scale  # USD: vectori rând
    op = xf.AddTransformOp()
    op.Set(Gf.Matrix4d(r.tolist()))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(xf.GetPrim())
    b = box.ComputeAlignedRange()
    if b.IsEmpty():
        raise RuntimeError(f"model gol: {url}")
    lo, hi = np.array(b.GetMin()), np.array(b.GetMax())
    r[3, :3] = [x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2, -lo[2]]
    op.Set(Gf.Matrix4d(r.tolist()))


def spawn_person(stage, path: str, root: str, usd: str, pose: dict, rot, xy, local=None, dusty=False, preview=False):
    """`local`: funcție care aduce fișierul pe disc (Isaac Lab: retrieve_file_path)."""
    src = f"{root}/{usd}"
    folder = os.path.dirname(usd)

    def full(tex):  # relativ la dosarul modelului, dacă nu e deja o cale absolută
        return tex if texture_path("", tex) == tex.replace("\\", "/") else f"{folder}/{tex}"

    for m in people.place(people.posed_person(local(src) if local else src, pose), rot, xy):
        tint = np.array(m["tint"])
        if dusty:  # praf de moloz pe haine și pe piele
            tint = 0.72 * tint + 0.28 * np.array([0.75, 0.71, 0.65])
        mat = make_material(stage, f"{path}/Looks/{m['name']}", {
            "tex": {k: full(v) for k, v in m["tex"].items()}, "tint": tuple(float(t) for t in tint)},
                            root, preview, local)
        write_mesh(stage, f"{path}/{m['name']}", m["points"], m["counts"], m["indices"], m["st"], mat, smooth=True)


def spawn_site(stage, prim_path: str, cfg, root: str | None = None, local=None, preview: bool = False):
    """Scrie tot decorul blocului. Întoarce prim-ul cu piesele care dispar în vederea în secțiune."""
    from pxr import UsdGeom  # noqa: PLC0415

    if root is None:
        from isaaclab.utils.assets import retrieve_file_path  # noqa: PLC0415

        root, local = assets_root(), retrieve_file_path
    UsdGeom.Xform.Define(stage, prim_path)
    top = UsdGeom.Xform.Define(stage, f"{prim_path}/doar_intreg")
    UsdGeom.Xform.Define(stage, f"{prim_path}/mereu")
    mats = {}
    for (name, full_only), mesh in dressed_site(cfg).items():
        if name not in mats:
            mats[name] = make_material(stage, f"{prim_path}/Looks/{name}", MATERIALS[name], root, preview, local)
        sub = "doar_intreg" if full_only else "mereu"
        write_trimesh(stage, f"{prim_path}/{sub}/{name}", mesh, mats[name], MATERIALS[name].get("tile", 1.0))
    for i, (usd, scale, rpy, x, y) in enumerate(FURNITURE):
        add_asset(stage, f"{prim_path}/mobila_{i}", f"{root}/{usd}", scale, rpy, x, y)
    # victima, pe spate, cu capul spre robot (−x); salvatorii, în curte, lângă punctul de start
    lying = people.euler((0, 0, 90)) @ people.euler((-90, 0, 0))
    vx, vy, _ = cfg.victim_pos
    spawn_person(stage, f"{prim_path}/victima", root, people.VICTIM, people.POSE_VICTIM, lying, (vx, vy), local, True, preview)
    vx, vy, _ = cfg.victim2_pos
    spawn_person(stage, f"{prim_path}/victima_2", root, people.VICTIM2, people.POSE_VICTIM2, lying, (vx, vy), local, True, preview)
    for i, (pose, yaw, xy) in enumerate(((people.POSE_STAND, 65, people.WAITING[0]), (people.POSE_RADIO, 120, people.WAITING[1]))):
        spawn_person(stage, f"{prim_path}/salvator_{i}", root, people.RESCUER, pose, people.euler((0, 0, yaw)), xy, local,
                     False, preview)
    return top.GetPrim()
