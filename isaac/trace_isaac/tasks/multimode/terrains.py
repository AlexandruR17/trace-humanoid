"""Teren cu tavan jos: o placă prăbușită (inel) deasupra unei podele cu moloz.

Robotul pornește în golul din mijloc (cer liber) și, ca să ajungă la marginea dalei de teren
(condiția curriculumului), trebuie să treacă pe sub placă. Dificultatea coboară placa:
de la 1.60 m (se trece în picioare) la 1.05 m (doar ghemuit).
"""
from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.terrains.trimesh.utils import make_border, make_plane
from isaaclab.utils import configclass


def low_ceiling_terrain(difficulty: float, cfg: LowCeilingTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    sx, sy = cfg.size
    cx, cy = sx / 2.0, sy / 2.0
    hi, lo = cfg.clearance_range[1], cfg.clearance_range[0]
    clearance = hi - difficulty * (hi - lo)

    meshes = [make_plane(cfg.size, 0.0, center_zero=False)]
    # placa (inel) cu fața de jos la înălțimea `clearance`
    meshes += make_border(
        cfg.slab_outer, cfg.slab_inner, cfg.slab_thickness, (cx, cy, clearance + cfg.slab_thickness / 2.0)
    )
    # moloz mărunt pe podea (în afara zonei de pornire)
    rng = np.random.default_rng()
    max_h = cfg.debris_height_range[0] + difficulty * (cfg.debris_height_range[1] - cfg.debris_height_range[0])
    n = 0
    while n < cfg.num_debris:
        x, y = rng.uniform(0.3, sx - 0.3), rng.uniform(0.3, sy - 0.3)
        if abs(x - cx) < cfg.slab_inner[0] / 2.0 and abs(y - cy) < cfg.slab_inner[1] / 2.0:
            continue
        ext = (rng.uniform(0.1, 0.4), rng.uniform(0.1, 0.4), rng.uniform(0.02, max_h))
        tf = trimesh.transformations.euler_matrix(0.0, 0.0, rng.uniform(0, np.pi))
        tf[:3, 3] = (x, y, ext[2] / 2.0)
        meshes.append(trimesh.creation.box(ext, tf))
        n += 1
    return meshes, np.array([cx, cy, 0.0])


@configclass
class LowCeilingTerrainCfg(SubTerrainBaseCfg):
    function: str = "{DIR}.terrains:low_ceiling_terrain"

    clearance_range: tuple[float, float] = (1.05, 1.60)
    """Înălțimea liberă sub placă [m] (min la dificultate 1, max la dificultate 0)."""
    slab_outer: tuple[float, float] = (7.0, 7.0)
    slab_inner: tuple[float, float] = (2.4, 2.4)
    slab_thickness: float = 0.25
    num_debris: int = 25
    debris_height_range: tuple[float, float] = (0.03, 0.10)
