"""Blocul prăbușit (zona de intervenție): un bloc P+4 cu o tronson prăbușit „în clătite” (pancake collapse).

Etajele au căzut unul peste altul și au lăsat goluri de supraviețuire la parter. Traseul robotului
(coordonate în lume, dala e centrată în origine; robotul pornește din curtea blocului, cu fața spre +x):

  x = -17 … -10 m  curtea blocului, moloz căzut                       -> mers
  x = -10 … -5.5 m gol sub placa primului etaj, înălțime 1.15 m        -> ghemuit
  x = -5.5 … -4.5  fisură deschisă spre cer
  x = -4.5 … -0.5  gol foarte strâmt, 0.75 m                           -> târâre
  x = -0.5 … 7.5 m camera de la parter rămasă întreagă (2.3 m), victima 1 -> ridicare, mers, căutare
  x = 7.75 … 12.5  camera a doua, dincolo de un perete rupt: victima 2 și un calorifer cald (sursă falsă)

Deasupra golurilor sunt plăcile celorlalte etaje, înclinate și decalate, până la ~6 m. Toată geometria de aici
e un singur mesh de teren, deci scanerele robotului (sol și tavan) o văd. Restul cartierului e în `city.py`.
"""
from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass


LANE, LANE_ROOM = 1.1, 2.0  # [m] de la axă: cât traseu rămâne fără sfărâmături, până la camere și în prima cameră

# mobilă și moloz care există doar în decor, dar pe care camera robotului le vede și le ocolește: (centru, dimensiuni, yaw)
OBSTACLES = [
    ((5.55, 0.65, 0.33), (1.15, 1.0, 0.55), 0.22),  # bucata de tavan de peste picioarele victimei 1
    ((3.0, -2.05, 0.4), (0.45, 1.44, 0.8), 0.2),  # televizorul
    ((5.2, -2.1, 0.25), (0.97, 0.57, 0.46), 1.13),  # scaunul
]


def box(size, center, rpy=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    tf = trimesh.transformations.euler_matrix(*rpy)
    tf[:3, 3] = center
    return trimesh.creation.box(size, tf)


class _Parts(list):
    kind = "placa"

    def append(self, mesh):
        super().append((self.kind, mesh))


def site_meshes(cfg: CollapsedBlockSiteCfg) -> list[trimesh.Trimesh]:
    """Geometria blocului prăbușit în coordonate de lume (fără podea)."""
    return [mesh for _, mesh in site_parts(cfg)]


def site_parts(cfg: CollapsedBlockSiteCfg) -> list[tuple[str, trimesh.Trimesh]]:
    """Aceleași piese, fiecare cu felul ei: placa, zid, perete, mobilier, calorifer, umplutura, strivit, moloz, sfaramatura.

    Felul îl folosește doar aspectul (`visuals.py`); pentru fizică și senzori contează doar mesh-urile."""
    rng = np.random.default_rng(cfg.seed)
    m = _Parts()
    (fx0, fx1), (fy0, fy1) = cfg.footprint_x, cfg.footprint_y
    cw = cfg.corridor_half_width
    T = 0.3  # grosimea plăcilor

    def slab(x0, x1, y0, y1, z_bottom, rpy=(0.0, 0.0, 0.0)):
        m.append(box((x1 - x0, y1 - y0, T), ((x0 + x1) / 2, (y0 + y1) / 2, z_bottom + T / 2), rpy))

    def rubble_wall(x0, x1, y_in, y_out, height):
        """Perete din bucăți de zidărie între y_in (spre coridor) și y_out, până la `height`."""
        m.kind = "zid"
        x = x0
        while x < x1:
            w = rng.uniform(0.6, 1.3)
            d = abs(y_out - y_in)
            yc = (y_in + y_out) / 2 + rng.uniform(-0.05, 0.05)
            m.append(box((w, d, height), (x + w / 2, yc, height / 2), (0, 0, rng.uniform(-0.05, 0.05))))
            x += w * rng.uniform(0.8, 0.95)
        m.kind = "placa"

    # --- golurile de pe traseu
    bx = cfg.crouch_x
    slab(bx[0], bx[1], fy0, fy1, cfg.crouch_clearance)
    rubble_wall(bx[0], bx[1], cw + 0.1, cw + 0.9, cfg.crouch_clearance)
    rubble_wall(bx[0], bx[1], -cw - 0.1, -cw - 0.9, cfg.crouch_clearance)
    cx = cfg.crawl_x
    slab(cx[0], cx[1], fy0, fy1, cfg.crawl_clearance, (0.0, 0.0, 0.0))
    rubble_wall(cx[0], cx[1], cw + 0.1, cw + 0.9, cfg.crawl_clearance)
    rubble_wall(cx[0], cx[1], -cw - 0.1, -cw - 0.9, cfg.crawl_clearance)
    # camera de la parter (pereți întregi, tavan la 2.3 m)
    rx = cfg.room_x
    slab(rx[0], fx1, fy0, fy1, cfg.room_height)
    m.kind = "perete"
    for y in (cfg.room_half_width + 0.125, -cfg.room_half_width - 0.125):
        m.append(box((rx[1] - rx[0], 0.25, cfg.room_height), ((rx[0] + rx[1]) / 2, y, cfg.room_height / 2)))
    # peretele dintre camere, cu o spărtură; apoi camera a doua
    r2, hw, gap = cfg.room2_x, cfg.room_half_width + 0.25, cfg.gap_y
    for y0, y1 in ((-hw, gap[0]), (gap[1], hw)):
        m.append(box((0.25, y1 - y0, cfg.room_height), (rx[1] + 0.125, (y0 + y1) / 2, cfg.room_height / 2)))
    for y in (hw - 0.125, -hw + 0.125):
        m.append(box((r2[1] - r2[0], 0.25, cfg.room_height), ((r2[0] + r2[1]) / 2, y, cfg.room_height / 2)))
    m.append(box((0.25, 2 * hw, cfg.room_height), (r2[1] + 0.125, 0.0, cfg.room_height / 2)))
    m.kind = "calorifer"
    m.append(box((0.12, 1.0, 0.6), cfg.radiator_pos))
    m.kind = "mobilier"
    # mobilier răsturnat în cameră (lângă pereți, nu pe traseu)
    for x, y, s in ((1.0, -1.9, (1.6, 0.6, 0.8)), (6.3, 1.8, (1.0, 0.8, 1.1)), (2.8, 2.0, (0.6, 0.6, 0.45))):
        m.append(box(s, (x, y, s[2] / 2), (0.0, 0.0, rng.uniform(-0.4, 0.4))))
    m.append(box((1.1, 1.63, 0.26), (11.55, 1.5, 0.13), (0.0, 0.0, 0.12)))  # bibliotecă răsturnată, camera a doua

    m.kind = "umplutura"
    # --- umplutură (pereți striviți) între plafonul golurilor și etajele căzute
    for x0, x1, z0 in ((bx[0], bx[1], cfg.crouch_clearance + T), (cx[0], cx[1], cfg.crawl_clearance + T)):
        x = x0
        while x < x1 - 0.1:
            w = min(rng.uniform(1.0, 2.0), x1 - x)  # nu depășește placa de dedesubt (fisura și camera rămân libere)
            h = cfg.pancake_base - z0
            m.append(box((w, fy1 - fy0 - rng.uniform(0, 1.5), h), (x + w / 2, rng.uniform(-0.4, 0.4), z0 + h / 2 + 0.02),
                         (rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), rng.uniform(-0.03, 0.03))))
            x += w
    # --- etajele căzute „în clătite”: două tronsoane, separate de fisura de deasupra traseului
    for x0, x1 in ((fx0, bx[1]), (cx[0], fx1)):
        z = cfg.pancake_base
        for k in range(cfg.pancake_layers):
            dx0, dx1 = rng.uniform(-0.6, 0.4), rng.uniform(-0.8, 0.5)
            dy = rng.uniform(-0.4, 0.4)
            rpy = (rng.uniform(-0.05, 0.05), rng.uniform(-0.06, 0.06), rng.uniform(-0.03, 0.03))
            m.kind = "placa"
            slab(x0 + dx0, x1 + dx1, fy0 + dy, fy1 + dy, z, rpy)
            m.kind = "strivit"
            # pereți striviți între plăci
            for _ in range(5):
                h = rng.uniform(0.25, 0.6)
                m.append(box((rng.uniform(1.0, 3.0), rng.uniform(0.2, 0.3), h),
                             (rng.uniform(x0 + 1, x1 - 1), rng.uniform(fy0 + 0.5, fy1 - 0.5), z + T + h / 2),
                             (0.0, 0.0, rng.uniform(0, np.pi))))
            z += T + rng.uniform(0.35, 0.7)
    m.kind = "placa"
    # plăci rupte care atârnă pe fața dinspre curte (în afara coridorului)
    for y0, y1 in ((cw + 1.2, fy1), (fy0, -cw - 1.2)):
        L = 4.0
        ang = np.arctan2(3.6, L)
        m.append(box((np.hypot(L, 3.6), y1 - y0, T), (fx0 - L / 2 + 0.3, (y0 + y1) / 2, 1.8 + 0.1), (0.0, ang, 0.0)))

    m.kind = "moloz"
    # --- moloz: grămezi pe marginea amprentei (nu pe intrarea coridorului) și moloz mărunt în curte
    for _ in range(cfg.num_rubble):
        side = rng.integers(0, 3)
        if side == 0:  # fața dinspre curte, lateral față de intrare
            x = rng.uniform(fx0 - 3.0, fx0 + 0.3)
            y = rng.choice([-1, 1]) * rng.uniform(cw + 1.0, fy1 + 1.5)
        elif side == 1:  # laturile lungi
            x = rng.uniform(fx0, fx1)
            y = rng.choice([-1, 1]) * rng.uniform(fy1 - 0.3, fy1 + 2.5)
        else:  # capătul dinspre blocul rămas în picioare
            x = rng.uniform(fx1 - 0.5, fx1 + 1.0)
            y = rng.uniform(fy0, fy1)
        e = (rng.uniform(0.3, 1.4), rng.uniform(0.3, 1.2), rng.uniform(0.2, 1.0))
        m.append(box(e, (x, y, e[2] / 2 * 0.8), (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0, np.pi))))
    m.kind = "sfaramatura"
    n = 0
    while n < cfg.num_small_debris:
        x, y = rng.uniform(cfg.start_x - 3, cfg.room_x[1] - 0.3), rng.uniform(-6.0, 6.0)
        if x > fx0 and abs(y) > cw:  # sub plăci doar pe traseu
            continue
        if x > cfg.room_x[0] and abs(y) > cfg.room_half_width:
            continue
        if abs(x - cfg.start_x) < 1.2 and abs(y) < 0.8:  # punctul de start rămâne liber
            continue
        e = (rng.uniform(0.08, 0.35), rng.uniform(0.08, 0.3), rng.uniform(0.03, 0.08))
        yaw, n = rng.uniform(0, np.pi), n + 1
        if abs(y) > (LANE_ROOM if x > cfg.room_x[0] else LANE):  # pe traseu rămân doar obstacolele din `debris.LAYOUT`
            m.append(box(e, (x, y, e[2] / 2), (0.0, 0.0, yaw)))
    return m


def collapsed_block_site(difficulty: float, cfg: CollapsedBlockSiteCfg) -> tuple[list, np.ndarray]:
    sx, sy = cfg.size
    shift = np.array([sx / 2, sy / 2, 0.0])  # din coordonate de lume (centrate) în coordonatele dalei
    meshes = [make_plane(cfg.size, 0.0, center_zero=False)]
    for mesh in site_meshes(cfg):
        mesh.apply_translation(shift)
        meshes.append(mesh)
    return meshes, np.array([cfg.start_x, 0.0, 0.0]) + shift


@configclass
class CollapsedBlockSiteCfg(SubTerrainBaseCfg):
    function: str = "{DIR}.site:collapsed_block_site"
    size: tuple[float, float] = (44.0, 32.0)
    seed: int = 1977
    start_x: float = -17.0
    footprint_x: tuple[float, float] = (-10.0, 14.0)
    footprint_y: tuple[float, float] = (-6.0, 6.0)
    corridor_half_width: float = 1.5
    crouch_x: tuple[float, float] = (-10.0, -5.5)
    crouch_clearance: float = 1.15
    crawl_x: tuple[float, float] = (-4.5, -0.5)
    crawl_clearance: float = 0.75
    room_x: tuple[float, float] = (-0.5, 7.5)
    room_height: float = 2.3
    room_half_width: float = 2.5
    pancake_base: float = 2.7
    pancake_layers: int = 4
    num_rubble: int = 70
    num_small_debris: int = 80
    room2_x: tuple[float, float] = (7.75, 12.5)
    gap_y: tuple[float, float] = (-1.9, -0.5)
    """Spărtura din peretele dintre camere."""
    radiator_pos: tuple[float, float, float] = (12.42, -1.2, 0.45)
    victim_pos: tuple[float, float, float] = (4.5, 0.6, 0.18)
    """Poziția victimei 1 în lume (conștientă, bate în moloz); capul spre −x."""
    victim2_pos: tuple[float, float, float] = (9.5, 1.55, 0.18)
    """Poziția victimei 2 (inconștientă, nu se aude); capul spre −x."""
