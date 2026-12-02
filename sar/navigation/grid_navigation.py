"""Adaptor care leagă harta + traversabilitatea + A* de managerul de misiune."""
from __future__ import annotations

import math

import numpy as np

from sar.config import Mode
from sar.navigation.elevation_map import ElevationMap
from sar.navigation.planner import astar, path_to_waypoints
from sar.navigation.traversability import classify


class GridNavigation:
    def __init__(self, emap: ElevationMap, objective: str = "time", plan_resolution: float = 0.2,
                 optimistic_unknown: bool = True):
        # optimistic_unknown=True: zonele necunoscute sunt considerate traversabile la planificare
        # (explorare optimistă; traseul se recalculează pe măsură ce harta se completează).
        # Altfel, "umflarea" obstacolelor ar bloca exact marginea zonei cunoscute (frontierele).
        self.emap = emap
        self.objective = objective
        self.optimistic_unknown = optimistic_unknown
        # planificăm pe o grilă mai grosieră (mai rapid), din harta fină
        self.factor = max(1, int(round(plan_resolution / emap.res)))
        self.modes = None
        self.refresh()

    def refresh(self):
        """Recalculează traversabilitatea după ce harta s-a actualizat."""
        e = self.emap
        fine = classify(np.where(e.known, e.ground, np.nan), e.clearance(), e.known, e.res,
                        unknown_mode=Mode.WALK if self.optimistic_unknown else None)
        f = self.factor
        nx, ny = fine.shape[0] // f, fine.shape[1] // f
        # o celulă grosieră ia modul cel mai restrictiv din celulele fine
        self.modes = fine[:nx * f, :ny * f].reshape(nx, f, ny, f).max(axis=(1, 3))
        known = e.known[:nx * f, :ny * f].reshape(nx, f, ny, f)
        self.known = known.mean(axis=(1, 3)) > 0.5
        self.res = e.res * f

    def _cell(self, xy):
        ij = np.floor((np.asarray(xy, dtype=float) - self.emap.origin) / self.res).astype(int)
        return np.clip(ij, 0, np.array(self.modes.shape) - 1)

    def _nearest_free(self, ij, radius=4):
        if self.modes[tuple(ij)] != Mode.BLOCKED:
            return ij
        best = None
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                c = ij + (dx, dy)
                if (0 <= c[0] < self.modes.shape[0] and 0 <= c[1] < self.modes.shape[1]
                        and self.modes[tuple(c)] != Mode.BLOCKED):
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, c)
        return None if best is None else best[1]

    def plan(self, start_xy, goal_xy):
        s, g = self._nearest_free(self._cell(start_xy)), self._nearest_free(self._cell(goal_xy))
        if s is None or g is None:
            return None
        path, _ = astar(self.modes, s, g, self.res, self.objective)
        if path is None:
            return None

        class _M:  # vedere a hărții grosiere pentru conversia celulă -> lume
            cell_to_world = staticmethod(lambda ij: self.emap.origin + (np.asarray(ij, float) + 0.5) * self.res)
        return path_to_waypoints(path, _M, spacing=2)

    def frontier_goals(self, start_xy, max_goals: int = 8, min_dist: float = 1.0):
        free = self.modes != Mode.BLOCKED
        unk = ~self.known
        nb = np.zeros_like(unk)
        nb[1:] |= unk[:-1]
        nb[:-1] |= unk[1:]
        nb[:, 1:] |= unk[:, :-1]
        nb[:, :-1] |= unk[:, 1:]
        cells = np.argwhere(free & self.known & nb)
        if len(cells) == 0:
            return []
        pts = self.emap.origin + (cells + 0.5) * self.res
        d = np.linalg.norm(pts - np.asarray(start_xy), axis=1)
        order = np.argsort(d)
        out = []
        for k in order:
            if d[k] < min_dist:
                continue
            if all(math.dist(pts[k], o) > 2.0 for o in out):
                out.append(pts[k])
            if len(out) >= max_goals:
                break
        return out
