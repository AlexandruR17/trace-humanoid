"""Managerul de misiune: mașină de stări pentru căutare și salvare.

Stări:
    EXPLORE       -> merge spre cea mai apropiată frontieră (zonă necunoscută)
    INVESTIGATE   -> merge spre un candidat (detecție termică sau sursă acustică)
    CONFIRM       -> stă pe loc și acumulează detecții; confirmă sau respinge
    RETURN        -> bateria ajunge doar pentru întoarcere (cu rezervă) sau explorarea e gata
    THERMAL_PAUSE -> motoarele sunt prea calde; robotul se oprește până se răcesc
    RECOVER       -> robotul a căzut; se cere ridicarea (politica stand-up)
    DONE          -> a ajuns la ieșire

Managerul nu depinde de Isaac: primește observații (MissionObs) și o interfață de
navigație, iar comenzile (VelocityCommand) merg la politica RL de locomoție.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Protocol

import numpy as np

from sar.config import MODES, Mode
from sar.mechatronics.battery import locomotion_energy_wh
from sar.navigation.planner import PathFollower, VelocityCommand, Waypoint, path_length


class State(Enum):
    EXPLORE = auto()
    INVESTIGATE = auto()
    CONFIRM = auto()
    RETURN = auto()
    THERMAL_PAUSE = auto()
    RECOVER = auto()
    DONE = auto()


@dataclass
class Detection:
    xy: np.ndarray
    confidence: float
    source: str  # "thermal" | "acoustic"


@dataclass
class MissionObs:
    t: float
    x: float
    y: float
    yaw: float
    fallen: bool = False
    battery_wh: float = 1e9
    max_winding_temp: float = 25.0
    detections: list[Detection] = field(default_factory=list)


class Navigation(Protocol):
    def plan(self, start_xy, goal_xy) -> list[Waypoint] | None: ...
    def frontier_goals(self, start_xy) -> list[np.ndarray]: ...


@dataclass
class MissionConfig:
    exit_xy: tuple = (0.0, 0.0)
    approach_dist: float = 1.2       # m, cât de aproape merge de un candidat
    confirm_time: float = 3.0        # s
    confirm_threshold: float = 0.6   # încrederea medie pentru confirmare
    candidate_min_conf: float = 0.4
    same_victim_dist: float = 1.5    # m
    battery_reserve_wh: float = 25.0
    battery_safety: float = 1.4      # factor peste energia estimată de întoarcere
    temp_pause: float = 95.0         # °C
    temp_resume: float = 80.0        # °C
    replan_period: float = 3.0       # s
    give_up_time: float = 60.0       # s, renunță la un obiectiv care nu e atins


class MissionManager:
    def __init__(self, nav: Navigation, cfg: MissionConfig | None = None):
        self.nav, self.cfg = nav, cfg or MissionConfig()
        self.state = State.EXPLORE
        self.prev_state = State.EXPLORE
        self.follower = PathFollower()
        self.goal: np.ndarray | None = None
        self.goal_set_t = 0.0
        self.last_plan_t = -1e9
        self.confirmed: list[np.ndarray] = []
        self.rejected: list[np.ndarray] = []
        self.failed_goals: list[np.ndarray] = []
        self.confirm_buf: list[float] = []
        self.confirm_start = 0.0
        self.candidate: Detection | None = None
        self.log: list[tuple[float, str]] = []
        self._return_path_len = 0.0

    # --- utilitare ---------------------------------------------------------
    def _set_state(self, s: State, t: float, msg: str = ""):
        if s != self.state:
            self.log.append((t, f"{self.state.name} -> {s.name}" + (f": {msg}" if msg else "")))
            self.prev_state = self.state
            self.state = s

    def _near_any(self, xy, pts, d) -> bool:
        return any(np.linalg.norm(np.asarray(xy) - p) < d for p in pts)

    def _set_goal(self, xy, obs: MissionObs) -> bool:
        path = self.nav.plan((obs.x, obs.y), xy)
        if not path:
            self.failed_goals.append(np.asarray(xy, dtype=float))
            return False
        self.goal = np.asarray(xy, dtype=float)
        self.goal_set_t = obs.t
        self.last_plan_t = obs.t
        self.follower.set_path(path)
        return True

    def _replan_if_needed(self, obs: MissionObs):
        if self.goal is not None and obs.t - self.last_plan_t > self.cfg.replan_period:
            path = self.nav.plan((obs.x, obs.y), self.goal)
            self.last_plan_t = obs.t
            if path:
                self.follower.set_path(path)

    def _energy_to_exit_wh(self, obs: MissionObs) -> float:
        # recalculat rar (planificarea e scumpă); între timp se folosește distanța în linie dreaptă
        straight = math.dist((obs.x, obs.y), self.cfg.exit_xy)
        dist = max(straight, self._return_path_len)
        return locomotion_energy_wh(dist, Mode.WALK) * self.cfg.battery_safety

    def update_return_estimate(self, obs: MissionObs):
        path = self.nav.plan((obs.x, obs.y), self.cfg.exit_xy)
        self._return_path_len = path_length(path, (obs.x, obs.y)) if path else 0.0

    def _best_candidate(self, obs: MissionObs) -> Detection | None:
        cands = [d for d in obs.detections
                 if d.confidence >= self.cfg.candidate_min_conf
                 and not self._near_any(d.xy, self.confirmed, self.cfg.same_victim_dist)
                 and not self._near_any(d.xy, self.rejected, self.cfg.same_victim_dist)
                 and not self._near_any(d.xy, self.failed_goals, self.cfg.same_victim_dist)]
        if not cands:
            return None
        # termicul are prioritate (mai precis); apoi cel mai apropiat
        return min(cands, key=lambda d: (d.source != "thermal", math.dist(d.xy, (obs.x, obs.y))))

    # --- pasul principal ---------------------------------------------------
    def update(self, obs: MissionObs) -> VelocityCommand:
        c = self.cfg
        stop = VelocityCommand(base_height=MODES[Mode.CROUCH].base_height, mode=Mode.CROUCH)

        # 1) siguranță: au prioritate față de orice altă stare
        if obs.fallen and self.state != State.RECOVER:
            self._set_state(State.RECOVER, obs.t, "cădere detectată (IMU)")
        if self.state == State.RECOVER:
            if obs.fallen:
                return VelocityCommand(vx=0, base_height=0.0, mode=Mode.CRAWL)  # => politica stand-up
            self._set_state(self.prev_state, obs.t, "robot ridicat")
            self.last_plan_t = -1e9

        if obs.max_winding_temp > c.temp_pause and self.state not in (State.THERMAL_PAUSE, State.DONE):
            self._set_state(State.THERMAL_PAUSE, obs.t, f"bobinaj {obs.max_winding_temp:.0f}°C")
        if self.state == State.THERMAL_PAUSE:
            if obs.max_winding_temp > c.temp_resume:
                return stop
            self._set_state(self.prev_state, obs.t, "motoare răcite")
            self.last_plan_t = -1e9

        # 2) energie: întoarcere dacă bateria ajunge doar pentru drumul spre ieșire
        if self.state not in (State.RETURN, State.DONE):
            if obs.battery_wh - c.battery_reserve_wh < self._energy_to_exit_wh(obs):
                self._set_state(State.RETURN, obs.t, f"baterie {obs.battery_wh:.0f} Wh")
                self.goal = None

        # 3) logica misiunii
        if self.state == State.EXPLORE:
            cand = self._best_candidate(obs)
            if cand is not None and self._set_goal(self._approach_point(cand.xy, obs), obs):
                self.candidate = cand
                self._set_state(State.INVESTIGATE, obs.t, f"candidat {cand.source} la {np.round(cand.xy, 1)}")
            elif self.goal is None or self.follower.done or obs.t - self.goal_set_t > c.give_up_time:
                if self.goal is not None and not self.follower.done:
                    self.failed_goals.append(self.goal)
                self.goal = None
                for fg in self.nav.frontier_goals((obs.x, obs.y)):
                    if not self._near_any(fg, self.failed_goals, 0.5) and self._set_goal(fg, obs):
                        break
                else:
                    self._set_state(State.RETURN, obs.t, "explorare completă")

        if self.state == State.INVESTIGATE:
            # actualizează ținta dacă vine o detecție mai precisă a aceluiași candidat
            for d in obs.detections:
                if d.source == "thermal" and math.dist(d.xy, self.candidate.xy) < c.same_victim_dist:
                    moved = math.dist(d.xy, self.candidate.xy) > 0.8 or self.candidate.source != "thermal"
                    self.candidate = d
                    if moved:  # ținta s-a precizat: recalculăm punctul de apropiere
                        self._set_goal(self._approach_point(d.xy, obs), obs)
            dist = math.dist((obs.x, obs.y), self.candidate.xy)
            if dist <= c.approach_dist + 0.3 or self.follower.done:
                self._set_state(State.CONFIRM, obs.t, f"la {dist:.1f} m de candidat")
                self.confirm_buf, self.confirm_start = [], obs.t
            elif obs.t - self.goal_set_t > c.give_up_time:
                self.failed_goals.append(np.asarray(self.candidate.xy))
                self._set_state(State.EXPLORE, obs.t, "candidat inaccesibil")
                self.goal = None

        if self.state == State.CONFIRM:
            for d in obs.detections:
                if d.source == "thermal" and math.dist(d.xy, self.candidate.xy) < c.same_victim_dist:
                    self.confirm_buf.append(d.confidence)
            if obs.t - self.confirm_start >= c.confirm_time:
                score = float(np.mean(self.confirm_buf)) if self.confirm_buf else 0.0
                if score >= c.confirm_threshold:
                    self.confirmed.append(np.asarray(self.candidate.xy, dtype=float))
                    self._set_state(State.EXPLORE, obs.t,
                                    f"VICTIMĂ CONFIRMATĂ #{len(self.confirmed)} la {np.round(self.candidate.xy, 1)} (scor {score:.2f})")
                else:
                    self.rejected.append(np.asarray(self.candidate.xy, dtype=float))
                    self._set_state(State.EXPLORE, obs.t, f"respins (scor {score:.2f})")
                self.goal = None
            else:
                return stop

        if self.state == State.RETURN:
            if math.dist((obs.x, obs.y), c.exit_xy) < 0.6:
                self._set_state(State.DONE, obs.t, "la ieșire")
            elif self.goal is None or not np.allclose(self.goal, c.exit_xy):
                if not self._set_goal(c.exit_xy, obs):
                    return stop

        if self.state == State.DONE:
            return stop

        self._replan_if_needed(obs)
        return self.follower.update(obs.x, obs.y, obs.yaw)

    def _approach_point(self, target_xy, obs: MissionObs):
        """Punct la approach_dist de victimă, pe direcția dinspre robot (nu călcăm pe victimă)."""
        t = np.asarray(target_xy, dtype=float)
        v = np.array([obs.x, obs.y]) - t
        n = np.linalg.norm(v)
        if n < 1e-6:
            return t
        return t + v / n * self.cfg.approach_dist
