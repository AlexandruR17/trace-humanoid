"""Hartă 2.5D cu sol ȘI tavan per celulă.

O hartă de înălțimi clasică reține doar solul. Noi avem nevoie și de "tavan"
(grinzi căzute, plăci înclinate), ca să știm dacă robotul trece în picioare,
ghemuit sau târâș. Pentru fiecare celulă:
    ground  = cel mai jos punct observat
    ceiling = cel mai jos punct aflat la cel puțin `overhang_gap` deasupra solului
Celulele neobservate sunt "necunoscute" (folosite la explorarea pe frontiere).
"""
from __future__ import annotations

import numpy as np


class ElevationMap:
    def __init__(self, size_x: float, size_y: float, resolution: float = 0.1,
                 origin=(0.0, 0.0), overhang_gap: float = 0.35, max_ceiling: float = 10.0):
        self.res = resolution
        self.origin = np.asarray(origin, dtype=float)
        self.nx, self.ny = int(round(size_x / resolution)), int(round(size_y / resolution))
        self.overhang_gap = overhang_gap
        self.max_ceiling = max_ceiling
        self.ground = np.full((self.nx, self.ny), np.inf)
        self.ceiling = np.full((self.nx, self.ny), np.inf)
        self.known = np.zeros((self.nx, self.ny), dtype=bool)

    # --- conversii -------------------------------------------------------
    def world_to_cell(self, xy) -> np.ndarray:
        return np.floor((np.asarray(xy)[..., :2] - self.origin) / self.res).astype(int)

    def cell_to_world(self, ij) -> np.ndarray:
        return self.origin + (np.asarray(ij, dtype=float) + 0.5) * self.res

    def in_bounds(self, ij) -> np.ndarray:
        ij = np.asarray(ij)
        return (ij[..., 0] >= 0) & (ij[..., 0] < self.nx) & (ij[..., 1] >= 0) & (ij[..., 1] < self.ny)

    # --- integrare puncte -------------------------------------------------
    def integrate_points(self, points: np.ndarray) -> None:
        """Adaugă un nor de puncte (K, 3) în coordonate lume (ex. LiDAR / height scanner)."""
        if len(points) == 0:
            return
        ij = self.world_to_cell(points)
        ok = self.in_bounds(ij)
        ij, z = ij[ok], points[ok, 2]
        flat = ij[:, 0] * self.ny + ij[:, 1]
        g = self.ground.ravel()
        np.minimum.at(g, flat, z)
        self.known.ravel()[flat] = True
        hi = z > g[flat] + self.overhang_gap
        np.minimum.at(self.ceiling.ravel(), flat[hi], z[hi])
        # dacă solul a coborât după o observație nouă, tavanul rămâne valid (e tot deasupra)

    def set_from_arrays(self, ground: np.ndarray, ceiling: np.ndarray, known=None) -> None:
        """Încarcă direct o hartă (util pentru teste și pentru harta "adevărată" din simulator)."""
        self.ground = ground.astype(float).copy()
        self.ceiling = ceiling.astype(float).copy()
        self.known = np.ones_like(ground, dtype=bool) if known is None else known.copy()

    def clearance(self) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            c = np.minimum(self.ceiling, self.ground + self.max_ceiling)
            return np.where(self.known, c - self.ground, np.nan)

    def frontier_cells(self, free_mask: np.ndarray) -> np.ndarray:
        """Celule cunoscute și traversabile care au cel puțin un vecin necunoscut. Returnează (K, 2)."""
        unk = ~self.known
        nb = np.zeros_like(unk)
        nb[1:] |= unk[:-1]
        nb[:-1] |= unk[1:]
        nb[:, 1:] |= unk[:, :-1]
        nb[:, :-1] |= unk[:, 1:]
        return np.argwhere(free_mask & self.known & nb)
