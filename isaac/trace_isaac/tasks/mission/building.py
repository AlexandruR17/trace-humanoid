"""Scena TRACE: un coridor dintr-o clădire prăbușită, pe care robotul îl parcurge de la un capăt la altul.

Zonele de-a lungul axei x (coordonate locale ale dalei, coridorul e centrat pe y = 4 m):

  0.0 –  6.0 m  zona A: cer liber, moloz mărunt pe jos            -> mers
  6.0 – 10.5 m  zona B: placă prăbușită, spațiu liber 1.15 m        -> ghemuit
 10.5 – 11.5 m  deschidere (cer liber)
 11.5 – 15.5 m  zona C: placă foarte joasă, spațiu liber 0.75 m     -> târâre
 15.5 – 23.5 m  zona D: camera în care se află victima, moloz mai mare pe margini

Pereții laterali (cu porțiuni rupte) și peretele din capăt închid coridorul.
Plăcile fac parte din același mesh ca podeaua, deci scanerele (sol și tavan) le văd.
"""
from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass


def _box(size, center, yaw: float = 0.0, tilt: tuple[float, float] = (0.0, 0.0)) -> trimesh.Trimesh:
    tf = trimesh.transformations.euler_matrix(tilt[0], tilt[1], yaw)
    tf[:3, 3] = center
    return trimesh.creation.box(size, tf)


def collapsed_building_terrain(difficulty: float, cfg: CollapsedBuildingTerrainCfg) -> tuple[list, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    sx, sy = cfg.size
    cy = sy / 2.0
    y0, y1 = cy - cfg.corridor_width / 2.0, cy + cfg.corridor_width / 2.0
    t = cfg.wall_thickness
    meshes = [make_plane(cfg.size, 0.0, center_zero=False)]

    # --- pereți laterali, din segmente de 1 m cu înălțimi diferite (porțiuni prăbușite)
    for x in np.arange(0.0, cfg.end_x, 1.0):
        for y in (y0 - t / 2.0, y1 + t / 2.0):
            h = cfg.wall_height if rng.random() > 0.25 else rng.uniform(0.6, 1.6)
            meshes.append(_box((1.0, t, h), (x + 0.5, y, h / 2.0)))
    # perete în capăt
    meshes.append(_box((t, cfg.corridor_width + 2 * t, cfg.wall_height), (cfg.end_x + t / 2.0, cy, cfg.wall_height / 2.0)))

    # --- plăci prăbușite (fața de jos la înălțimea `clearance`), sprijinite pe pereți
    for (xa, xb), clearance in ((cfg.crouch_zone, cfg.crouch_clearance), (cfg.crawl_zone, cfg.crawl_clearance)):
        meshes.append(
            _box(
                (xb - xa, cfg.corridor_width + 2 * t, cfg.slab_thickness),
                ((xa + xb) / 2.0, cy, clearance + cfg.slab_thickness / 2.0),
            )
        )
        # bucăți de placă ruptă pe marginea de intrare (nu blochează mijlocul coridorului)
        for side in (y0 + 0.35, y1 - 0.35):
            meshes.append(_box((0.6, 0.5, 0.25), (xa - 0.4, side, 0.125), yaw=rng.uniform(-0.5, 0.5)))

    # --- moloz mărunt pe toată podeaua (3–8 cm), plus moloz mare lângă pereți în zona victimei
    n = 0
    while n < cfg.num_small_debris:
        x, y = rng.uniform(0.8, cfg.end_x - 0.3), rng.uniform(y0 + 0.1, y1 - 0.1)
        if x < 2.0 and abs(y - cy) < 0.6:  # zona de pornire rămâne liberă
            continue
        ext = (rng.uniform(0.08, 0.3), rng.uniform(0.08, 0.3), rng.uniform(0.03, 0.08))
        meshes.append(_box(ext, (x, y, ext[2] / 2.0), yaw=rng.uniform(0, np.pi)))
        n += 1
    for _ in range(cfg.num_large_debris):
        x = rng.uniform(cfg.crawl_zone[1] + 0.5, cfg.end_x - 0.5)
        y = y0 + 0.4 if rng.random() < 0.5 else y1 - 0.4
        ext = (rng.uniform(0.4, 0.9), rng.uniform(0.3, 0.6), rng.uniform(0.2, 0.5))
        meshes.append(_box(ext, (x, y, ext[2] / 2.0), yaw=rng.uniform(-0.6, 0.6)))

    origin = np.array([cfg.start_x, cy, 0.0])
    return meshes, origin


@configclass
class CollapsedBuildingTerrainCfg(SubTerrainBaseCfg):
    function: str = "{DIR}.building:collapsed_building_terrain"
    size: tuple[float, float] = (25.0, 8.0)
    seed: int = 7
    corridor_width: float = 3.0
    wall_thickness: float = 0.25
    wall_height: float = 2.5
    end_x: float = 23.5
    start_x: float = 1.0
    crouch_zone: tuple[float, float] = (6.0, 10.5)
    crouch_clearance: float = 1.15
    crawl_zone: tuple[float, float] = (11.5, 15.5)
    crawl_clearance: float = 0.75
    slab_thickness: float = 0.3
    num_small_debris: int = 60
    num_large_debris: int = 8
    victim_pos: tuple[float, float, float] = (20.5, 4.6, 0.18)
    """Poziția victimei (coordonate locale ale dalei)."""
