"""Ridicarea după o cădere, fără antrenament: întoarcere pe burtă -> genunchii sub el -> patru labe; de acolo continuă
ridicarea din `quad_gait.py`, aceeași ca la ieșirea de sub plăci.

Pozițiile-cheie sunt calculate în `getup.npz` (optimizate în MuJoCo, cu rigiditățile și cuplurile din `robots.py`), iar
trecerile dintre ele sunt line. După fiecare etapă se verifică din înclinarea bazinului unde a ajuns robotul; dacă nu a reușit,
se odihnește o clipă și reia, în loc să se zbată. Modulul folosește doar numpy.
"""
from __future__ import annotations

import os

import numpy as np

from .quad_gait import _smooth

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "getup.npz")
PRONE = 0.85  # cât de mult privește bazinul în jos ca robotul să fie „pe burtă” (1 = perfect)
BACK = -0.5  # sub atât e „pe spate”; între ele e pe o parte
REST = 0.5  # [s] după cădere sau după o încercare nereușită stă nemișcat
STILL = 0.6  # [rad/s] așteaptă să se oprească din rostogolit
TRIES = 4


class GetUp:
    def __init__(self, joint_names: list[str], path: str = DATA):
        z = np.load(path)
        src, names = [str(n) for n in z["names"]], list(joint_names)
        order = [src.index(n) for n in names]
        self.roll, self.roll_t = z["roll"][:, order], z["roll_t"]
        self.back, self.back_t = z["back"][:, order], z["back_t"]
        self.push, self.push_t = z["push"][:, order], z["push_t"]
        other = [n.replace("left_", "R_").replace("right_", "left_").replace("R_", "right_") for n in names]
        self.swap = [names.index(n) for n in other]
        side = ("roll", "yaw", "torso", "zero", "one", "two", "three", "four", "five", "six")
        self.sign = np.array([-1.0 if any(k in n for k in side) else 1.0 for n in names])
        for i, n in enumerate(names):  # „zero” (degetul mare) se îndoaie la fel la ambele mâini
            if "zero" in n:
                self.sign[i] = 1.0
        self.phase = "GATA"

    def mirror(self, q):
        """Aceeași poziție, oglindită stânga-dreapta."""
        return q[..., self.swap] * self.sign

    def start(self, q_now: np.ndarray):
        self.q = np.array(q_now, float)
        self.tries = 0
        self._go("ODIHNA", [self.q], [REST])

    def _go(self, phase: str, keys, times):
        self.phase, self.t = phase, 0.0
        self.seq, self.ends = [self.q.copy(), *keys], np.cumsum([0.0, *times])

    @property
    def done(self) -> bool:
        """E în patru labe (sau a renunțat: vezi `failed`)."""
        return self.phase in ("GATA", "ESEC")

    @property
    def failed(self) -> bool:
        return self.phase == "ESEC"

    def step(self, dt: float, gravity_b, ang_vel_b) -> np.ndarray:
        """`gravity_b` = direcția gravitației, `ang_vel_b` = viteza unghiulară, ambele în cadrul bazinului."""
        self.t += dt
        if self.done:
            return self.q
        if self.t >= self.ends[-1]:
            self.q = self.seq[-1].copy()
            g = np.asarray(gravity_b, float)
            still = float(np.linalg.norm(ang_vel_b)) < STILL or self.t > self.ends[-1] + 1.5
            if not still:
                return self.q
            if self.phase == "RIDICA" and g[0] > 0.6 and abs(g[1]) < 0.35:
                self.phase = "GATA"
            elif self.phase in ("RIDICA", "INTOARCE") and g[0] <= PRONE:
                self.tries += 1
                self._go("ESEC" if self.tries >= TRIES else "ODIHNA", [self.q], [0.3])
            elif g[0] > PRONE:
                self._go("RIDICA", self.push, self.push_t)
            else:  # pe spate sau pe o parte: se întoarce spre partea pe care e deja înclinat
                keys, times = (self.back, self.back_t) if g[0] < BACK else (self.roll, self.roll_t)
                self._go("INTOARCE", keys if g[1] > 0 else self.mirror(keys), times)
            return self.q
        s = min(int(np.searchsorted(self.ends, self.t, side="right")) - 1, len(self.seq) - 2)
        u = _smooth((self.t - self.ends[s]) / (self.ends[s + 1] - self.ends[s]))
        self.q = (1 - u) * self.seq[s] + u * self.seq[s + 1]
        return self.q
