"""Patru labe fără antrenament: coborâre în secvență fixă + ciclu de mers calculat prin cinematică inversă.

Mișcarea e gata calculată în `quad_gait.npz` (ținte de articulații), pe modelul G1 cu 37 de articulații, același
ca în Isaac Lab. A fost optimizată în MuJoCo cu rigiditățile și cuplurile din `robots.py`:
  - coborârea: ghemuit adânc -> mâinile pe sol -> patru labe (~2.7 s, treceri line);
  - mersul: ciclu „lateral” (picior stâng, mână stângă, picior drept, mână dreaptă), ~0.33 m/s, cu rotire ±0.4 rad/s;
  - ridicarea: își aduce picioarele sub el cu pași mici, mâinile rămân pe sol, apoi ghemuit și în picioare (~5 s),
    cu echilibrare din glezne după înclinarea bazinului.

Modulul folosește doar numpy, deci același cod rulează și în Isaac (`scripts/trace_mission.py`), și în MuJoCo.
"""
from __future__ import annotations

import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quad_gait.npz")


def _smooth(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class QuadGait:
    """Dă ținta de poziție a fiecărei articulații [rad], în ordinea `joint_names`."""

    def __init__(self, joint_names: list[str], path: str = DATA, tempo: tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self.t_down, self.t_walk, self.t_up = tempo  # de câte ori mai repede: coborârea, pașii, ridicarea
        z = np.load(path)
        src = [str(n) for n in z["names"]]
        order = [src.index(n) for n in joint_names]
        self.table = z["table"][..., order]  # [viteză, rotire, fază, articulație]
        self.speeds, self.turns, self.period = z["speeds"], z["turns"], float(z["period"])
        self.keys, self.key_times = z["keys"][:, order], z["key_times"]
        self.stance = z["stance"][order]
        # cât din decalajul picioarelor (unul mai în față, la oprirea din mers) se păstrează în fiecare poziție
        self.keep = z["keep"] if "keep" in z else np.zeros(len(self.keys))
        names = list(joint_names)
        self.pairs = [
            (names.index(f"left_{j}"), names.index(f"right_{j}"))
            for j in ("hip_pitch_joint", "knee_joint", "ankle_pitch_joint")
        ]
        # ridicarea: traiectorie la 50 Hz, înclinarea dorită a bazinului și câștigurile de echilibrare din glezne
        self.rise, self.rise_pitch = z["rise"][:, order], z["rise_pitch"]
        self.rise_squat, self.rise_gains = float(z["rise_squat"]), z["rise_gains"]
        self.ankles = [(names.index(f"{s}_ankle_pitch_joint"), names.index(f"{s}_ankle_roll_joint")) for s in ("left", "right")]
        self.t_rise = 0.0
        self.phase = self.v = self.w = 0.0
        self.seq, self.ends, self.t = [self.stance, self.stance], np.array([0.0, 1.0]), 1.0
        self.walk = 0.0  # 0 = stă în patru labe, 1 = ciclul de mers
        self.last = self.stance.copy()

    def start(self, q_now: np.ndarray, already_low: bool = False):
        """Pornește de la țintele curente `q_now`: coborâre completă sau, dacă e deja jos, direct așezarea."""
        if already_low:
            self.seq, times = [q_now, self.stance], [1.0]
        else:
            split = np.zeros_like(q_now)  # partea antisimetrică stânga-dreapta a picioarelor
            for a, b in self.pairs:
                split[a] = (q_now[a] - q_now[b]) / 2
                split[b] = -split[a]
            keys = [k + c * split for k, c in zip(self.keys, self.keep)]
            self.seq, times = [q_now, *keys, self.stance], list(self.key_times)
        self.ends = np.cumsum([0.0, *times]) / self.t_down
        self.t = self.phase = self.v = self.w = self.walk = 0.0

    @property
    def settling(self) -> bool:
        """Adevărat cât timp coboară și se așază (încă 0.5 s după ultima poziție)."""
        return self.t < self.ends[-1] + 0.5

    def _lookup(self) -> np.ndarray:
        def cell(grid, x):
            x = min(max(x, grid[0]), grid[-1])
            i = min(int(np.searchsorted(grid, x, side="right")) - 1, len(grid) - 2)
            return i, (x - grid[i]) / (grid[i + 1] - grid[i])

        (i, a), (j, b) = cell(self.speeds, self.v / self.t_walk), cell(self.turns, self.w / self.t_walk)
        n = self.table.shape[2]
        k = (self.phase % 1.0) * n
        k0, c = int(k) % n, k - int(k)
        t = (1 - c) * self.table[:, :, k0] + c * self.table[:, :, (k0 + 1) % n]
        return (1 - a) * ((1 - b) * t[i, j] + b * t[i, j + 1]) + a * ((1 - b) * t[i + 1, j] + b * t[i + 1, j + 1])

    def step(self, dt: float, vx: float, wz: float) -> np.ndarray:
        self.t += dt
        if self.settling:
            s = min(int(np.searchsorted(self.ends, self.t, side="right")) - 1, len(self.seq) - 1)
            if s >= len(self.seq) - 1:
                self.last = self.stance.copy()
            else:
                u = _smooth((self.t - self.ends[s]) / (self.ends[s + 1] - self.ends[s]))
                self.last = (1 - u) * self.seq[s] + u * self.seq[s + 1]
            return self.last
        moving = vx > 0.02 or abs(wz) > 0.05
        self.walk = min(max(self.walk + (dt if moving else -dt) / 0.5, 0.0), 1.0)
        self.v += min(max(vx - self.v, -0.5 * dt), 0.5 * dt)  # accelerație limitată
        self.w += 0.1 * (wz - self.w)
        if self.walk > 0.0:
            self.phase += dt * self.t_walk / self.period
        self.last = (1 - self.walk) * self.stance + self.walk * self._lookup()
        return self.last

    # --- ridicarea din patru labe
    STOP, BLEND, RATE = 0.8, 0.3, 50.0  # [s] oprirea mersului, [s] trecerea spre traiectorie, [Hz]

    def start_rise(self):
        self.t_rise = 0.0

    @property
    def rise_time(self) -> float:
        return self.STOP + (len(self.rise) - 1) / self.RATE / self.t_up

    @property
    def rise_done(self) -> bool:
        return self.t_rise >= self.rise_time

    def rise_step(self, dt: float, gravity_b, ang_vel_b) -> np.ndarray:
        """Un pas de ridicare. `gravity_b` = direcția gravitației, `ang_vel_b` = viteza unghiulară, în cadrul bazinului."""
        self.t_rise += dt
        if self.t_rise <= self.STOP:
            return self.step(dt, 0.0, 0.0)
        t = (self.t_rise - self.STOP) * self.t_up
        k = min(t * self.RATE, len(self.rise) - 1.0)
        i = min(int(k), len(self.rise) - 2)
        a = k - i
        q = (1 - a) * self.rise[i] + a * self.rise[i + 1]
        b = min(t / self.BLEND, 1.0)
        q = (1 - b) * self.last + b * q
        pitch = np.arctan2(gravity_b[0], -gravity_b[2]) - ((1 - a) * self.rise_pitch[i] + a * self.rise_pitch[i + 1])
        roll = np.arctan2(-gravity_b[1], -gravity_b[2])
        on = min(max((k - self.rise_squat) / self.RATE / 0.3, 0.0), 1.0)  # doar după ce ridică mâinile
        kp, kd, kr, krd = self.rise_gains
        for p, r in self.ankles:
            q[p] += on * min(max(kp * pitch + kd * ang_vel_b[1], -1.2), 1.2)
            q[r] += on * min(max(kr * roll + krd * ang_vel_b[0], -1.2), 1.2)
        return q
