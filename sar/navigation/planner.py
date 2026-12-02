"""Planificator A* multi-mod + urmăritor de traseu.

Starea de căutare este (celulă, mod). Într-o celulă robotul poate folosi orice mod
cel puțin la fel de restrictiv ca cel cerut (poate merge ghemuit și unde ar putea
merge în picioare). Astfel planificatorul decide singur dacă merită să rămână
ghemuit pe o porțiune scurtă sau să se ridice (schimbarea modului costă timp).

Obiectiv: "time" (secunde) sau "energy" (Wh, din costul de transport al modului).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from sar.config import BASE_POWER_W, G, MODES, MOVABLE_MODES, ROBOT_MASS, Mode

NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


@dataclass
class Waypoint:
    x: float
    y: float
    mode: Mode


def _move_cost(dist: float, mode: Mode, objective: str) -> float:
    spec = MODES[mode]
    if objective == "time":
        return dist / spec.max_speed
    e = spec.cost_of_transport * ROBOT_MASS * G * dist + BASE_POWER_W * dist / spec.max_speed
    return e / 3600.0


def _switch_cost(mode: Mode, objective: str) -> float:
    t = MODES[mode].switch_time
    return t if objective == "time" else BASE_POWER_W * t * 1.5 / 3600.0


def astar(modes: np.ndarray, start, goal, resolution: float, objective: str = "time",
          unknown_penalty: np.ndarray | None = None, max_expansions: int = 2_000_000):
    """modes: matrice Mode per celulă. start/goal: indici de celulă (i, j).

    Returnează (listă de (i, j, Mode), cost) sau (None, inf).
    """
    nx, ny = modes.shape
    start, goal = tuple(int(v) for v in start), tuple(int(v) for v in goal)
    if modes[goal] == Mode.BLOCKED or modes[start] == Mode.BLOCKED:
        return None, math.inf
    best_rate = _move_cost(resolution, Mode.WALK, objective) / resolution

    def h(c):
        return math.hypot(c[0] - goal[0], c[1] - goal[1]) * resolution * best_rate

    start_mode = Mode(modes[start])
    start_state = (start, start_mode)
    g_score = {start_state: 0.0}
    parent = {start_state: None}
    openq = [(h(start), 0.0, start, int(start_mode))]
    expansions = 0
    while openq:
        f, g, cell, m = heapq.heappop(openq)
        m = Mode(m)
        state = (cell, m)
        if g > g_score.get(state, math.inf):
            continue
        if cell == goal:
            path, s = [], state
            while s is not None:
                path.append((s[0][0], s[0][1], s[1]))
                s = parent[s]
            return path[::-1], g
        expansions += 1
        if expansions > max_expansions:
            break
        for dx, dy in NEIGHBORS:
            n = (cell[0] + dx, cell[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny):
                continue
            req = modes[n]
            if req == Mode.BLOCKED:
                continue
            # pe diagonală, ambele celule laterale trebuie să fie traversabile
            if dx and dy and (modes[cell[0] + dx, cell[1]] == Mode.BLOCKED
                              or modes[cell[0], cell[1] + dy] == Mode.BLOCKED):
                continue
            dist = resolution * (math.sqrt(2) if dx and dy else 1.0)
            for nm in MOVABLE_MODES:
                if nm < req:
                    continue
                cost = _move_cost(dist, nm, objective)
                if nm != m:
                    cost += _switch_cost(nm, objective)
                if unknown_penalty is not None:
                    cost *= unknown_penalty[n]
                ng = g + cost
                ns = (n, nm)
                if ng < g_score.get(ns, math.inf):
                    g_score[ns] = ng
                    parent[ns] = state
                    heapq.heappush(openq, (ng + h(n), ng, n, int(nm)))
    return None, math.inf


def path_to_waypoints(path, emap, spacing: int = 3) -> list[Waypoint]:
    """Rărește traseul (păstrează mereu punctele unde se schimbă modul)."""
    if not path:
        return []
    out = []
    for k, (i, j, m) in enumerate(path):
        mode_change = k > 0 and m != path[k - 1][2]
        if k % spacing == 0 or mode_change or k == len(path) - 1:
            x, y = emap.cell_to_world((i, j))
            out.append(Waypoint(float(x), float(y), Mode(m)))
    return out


def path_length(waypoints: list[Waypoint], start_xy=None) -> float:
    pts = ([tuple(start_xy)] if start_xy is not None else []) + [(w.x, w.y) for w in waypoints]
    return float(sum(math.dist(a, b) for a, b in zip(pts, pts[1:])))


@dataclass
class VelocityCommand:
    vx: float = 0.0      # m/s, în cadrul robotului
    vy: float = 0.0
    wz: float = 0.0      # rad/s
    base_height: float = MODES[Mode.WALK].base_height
    mode: Mode = Mode.WALK


class PathFollower:
    """Pure pursuit: transformă traseul în comenzi (vx, vy, wz, înălțime bazin) pentru politica RL."""

    def __init__(self, lookahead: float = 0.6, k_yaw: float = 1.5, max_wz: float = 1.0,
                 goal_tol: float = 0.25):
        self.lookahead, self.k_yaw, self.max_wz, self.goal_tol = lookahead, k_yaw, max_wz, goal_tol
        self.path: list[Waypoint] = []
        self.idx = 0

    def set_path(self, path: list[Waypoint]):
        self.path, self.idx = list(path), 0

    @property
    def done(self) -> bool:
        return not self.path or self.idx >= len(self.path)

    def update(self, x: float, y: float, yaw: float, speed_scale: float = 1.0) -> VelocityCommand:
        if self.done:
            return VelocityCommand()
        # avansează indexul peste punctele deja atinse
        while self.idx < len(self.path) - 1 and math.dist((x, y), (self.path[self.idx].x, self.path[self.idx].y)) < self.lookahead:
            self.idx += 1
        target = self.path[self.idx]
        if self.idx == len(self.path) - 1 and math.dist((x, y), (target.x, target.y)) < self.goal_tol:
            self.idx = len(self.path)
            return VelocityCommand(mode=target.mode, base_height=MODES[target.mode].base_height)
        # modul = cel mai restrictiv dintre punctele din jurul robotului și ținta curentă:
        # robotul se ridică abia după ce a ieșit complet de sub obstacol
        lo = max(0, self.idx - 4)
        k_close = min(range(lo, self.idx + 1),
                      key=lambda k: math.dist((x, y), (self.path[k].x, self.path[k].y)))
        mode = max(self.path[k].mode for k in range(max(0, k_close - 1), self.idx + 1))
        spec = MODES[mode]
        dx, dy = target.x - x, target.y - y
        err = math.atan2(dy, dx) - yaw
        err = math.atan2(math.sin(err), math.cos(err))
        wz = max(-self.max_wz, min(self.max_wz, self.k_yaw * err))
        vx = spec.max_speed * speed_scale * max(0.0, math.cos(err)) ** 2
        return VelocityCommand(vx=vx, vy=0.0, wz=wz, base_height=spec.base_height, mode=mode)
