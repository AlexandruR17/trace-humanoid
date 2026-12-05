"""Teren pentru antrenamentul de târâre: podea cu bucăți mici de moloz.

Bucățile au aceleași dimensiuni ca molozul mărunt din scena misiunii (`mission/site.py`):
8–35 × 8–30 cm în plan, 3–8 cm înălțime, rotite la întâmplare. Câteva sunt puțin mai înalte (până la 10 cm).
Numărul de bucăți crește cu dificultatea dalei (10 pe dalele ușoare, 70 pe cele grele, pe 8 × 8 m).
"""

from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass


def debris_field(difficulty: float, cfg: DebrisFieldCfg) -> tuple[list, np.ndarray]:
    sx, sy = cfg.size
    rng = np.random.default_rng()
    meshes = [make_plane(cfg.size, 0.0, center_zero=False)]
    n = int(round(cfg.num_pieces[0] + difficulty * (cfg.num_pieces[1] - cfg.num_pieces[0])))
    cx, cy = sx / 2, sy / 2
    placed = 0
    while placed < n:
        x, y = rng.uniform(0.3, sx - 0.3), rng.uniform(0.3, sy - 0.3)
        if (x - cx) ** 2 + (y - cy) ** 2 < cfg.free_radius**2:  # locul de pornire rămâne liber
            continue
        hmax = cfg.max_height if rng.random() < 0.15 else 0.08
        e = (rng.uniform(0.08, 0.35), rng.uniform(0.08, 0.30), rng.uniform(0.03, hmax))
        tf = trimesh.transformations.euler_matrix(0.0, 0.0, rng.uniform(0, np.pi))
        tf[:3, 3] = (x, y, e[2] / 2)
        meshes.append(trimesh.creation.box(e, tf))
        placed += 1
    return meshes, np.array([cx, cy, 0.0])


@configclass
class DebrisFieldCfg(SubTerrainBaseCfg):
    function: str = "{DIR}.terrain:debris_field"
    size: tuple[float, float] = (8.0, 8.0)
    num_pieces: tuple[int, int] = (10, 70)
    max_height: float = 0.10
    free_radius: float = 0.6
