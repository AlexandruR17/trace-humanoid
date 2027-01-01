"""Robotul își corectează poziția după pereți, fără GPS și fără hartă dată dinainte (SLAM 2D).

Filtrul din `state_estimator.py` adună erori mici la fiecare pas. Aici scanarea de acum e așezată peste harta făcută din cele
dinainte: se încearcă poziții apropiate și se ia cea la care punctele cad cel mai bine pe pereții știuți. Cât de ascuțit e maximul
spune și cât de sigură e corecția: pe un coridor lung, de-a lungul lui nu se poate ști, deci acolo filtrul nu e corectat.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt

RES, MARGIN = 0.05, 1.0  # [m] celula hărții; cât trece harta de scanarea folosită
LOW, HIGH = 0.25, 2.0  # [m] felia de înălțime din care se iau pereții și mobila
SIGMA = 0.07  # [m] cât de aproape de un perete trebuie să cadă un punct
NEAR = 6.0  # [m] punctele mai depărtate sunt prea rare ca să ajute
POINTS, ENOUGH = 260, 40  # câte puncte se folosesc; sub atâtea nu corectează
GOOD = 0.55  # partea de puncte care trebuie să se potrivească
STEP, TURN = 0.25, math.radians(12)  # cât se mișcă între două scanări puse pe hartă
SURE = 2  # de câte ori trebuie văzută o celulă ca să conteze


def shift(points, pose):
    """Din reperul robotului în cel al hărții."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.asarray(points) @ np.array([[c, s], [-s, c]]) + (pose[0], pose[1])


class ScanMatcher:
    def __init__(self, x_range=(-24.0, 16.0), y_range=(-9.0, 9.0), seed: int = 0):
        self.o = np.array([x_range[0], y_range[0]])
        self.shape = (round((x_range[1] - x_range[0]) / RES), round((y_range[1] - y_range[0]) / RES))
        self.seen = np.zeros(self.shape, np.int16)
        self.rng = np.random.default_rng(seed)
        self.last = None  # unde a fost pusă ultima scanare pe hartă
        self.fixes, self.score = 0, 0.0

    def pick(self, points, origin, top: float = HIGH) -> np.ndarray:
        """Din punctele 3D, cele utile, în plan: câte unul pe celulă, ca un perete apropiat să nu le acopere pe restul.
        `top`: înălțimea tavanului de deasupra; ce e mai sus e placă, nu perete."""
        p = np.asarray(points, float).reshape(-1, 3)
        p = p[(p[:, 2] > LOW) & (p[:, 2] < min(top, HIGH))][:, :2]
        p = p[np.hypot(p[:, 0] - origin[0], p[:, 1] - origin[1]) < NEAR]
        if not len(p):
            return p
        _, first = np.unique(np.round(p / RES).astype(int), axis=0, return_index=True)
        p = p[first]
        return p if len(p) <= POINTS else p[self.rng.choice(len(p), POINTS, replace=False)]

    def _cells(self, p):
        ij = np.floor((p - self.o) / RES).astype(int)
        return ij, ((ij >= 0) & (ij < self.shape)).all(-1)

    def match(self, local, pose):
        """`local`: punctele în reperul robotului. Întoarce (poziția corectată, covarianța 3×3) sau None."""
        if len(local) < ENOUGH or self.last is None:
            return None
        world = shift(local, pose)
        lo = np.clip(np.floor((world.min(0) - MARGIN - self.o) / RES).astype(int), 0, np.array(self.shape) - 2)
        hi = np.clip(np.ceil((world.max(0) + MARGIN - self.o) / RES).astype(int), lo + 1, self.shape)
        known = self.seen[lo[0]:hi[0], lo[1]:hi[1]] >= SURE
        if known.sum() < ENOUGH:
            return None
        field = np.exp(-0.5 * (distance_transform_edt(~known) * RES / SIGMA) ** 2).ravel()
        h, w = known.shape

        def scores(around, reach, step, turn, turns):
            k = np.arange(-reach, reach + 1) * step
            out, poses = [], []
            for a in np.linspace(-turn, turn, turns):
                p = (shift(local, (around[0], around[1], around[2] + a)) - self.o) / RES - lo
                i = np.floor(p[:, 0, None] + k / RES).astype(int)
                j = np.floor(p[:, 1, None] + k / RES).astype(int)
                i, j, ok_i, ok_j = np.clip(i, 0, h - 1), np.clip(j, 0, w - 1), (i >= 0) & (i < h), (j >= 0) & (j < w)
                f = field[(i[:, :, None] * w + j[:, None, :])] * (ok_i[:, :, None] & ok_j[:, None, :])
                out.append(f.mean(0))
                poses.append(a)
            return np.array(out), np.array(poses), k

        best = np.array(pose, float)
        for reach, step, turn, turns in ((4, 0.08, math.radians(4), 9), (4, 0.03, math.radians(1.0), 9)):
            s, a, k = scores(best, reach, step, turn, turns)
            n = np.unravel_index(int(np.argmax(s)), s.shape)
            best = best + (k[n[1]], k[n[2]], a[n[0]])
        self.score = float(s.max())
        if self.score < GOOD:
            return None
        # cât de ascuțit e maximul: pozițiile aproape la fel de bune dau covarianța
        p = np.exp(np.clip((s - s.max()) * 60.0, -50, 0))
        p /= p.sum()
        A, X, Y = np.meshgrid(a, k, k, indexing="ij")
        d = np.stack([X.ravel(), Y.ravel(), A.ravel()], 1)
        d = d - p.ravel() @ d
        cov = (d * p.ravel()[:, None]).T @ d
        flat = np.sqrt(np.diag(cov)[:2]) > 0.06  # maximul se întinde până la marginea căutării: direcția nu se vede
        return best, cov + np.diag([0.02**2 + 4.0 * flat[0], 0.02**2 + 4.0 * flat[1], math.radians(0.4) ** 2])

    def add(self, local, pose):
        """Pune scanarea pe hartă, dacă robotul s-a mișcat destul de la ultima."""
        if len(local) < ENOUGH:
            return
        if self.last is not None and math.hypot(pose[0] - self.last[0], pose[1] - self.last[1]) < STEP and abs(
                (pose[2] - self.last[2] + math.pi) % (2 * math.pi) - math.pi) < TURN:
            return
        ij, ok = self._cells(shift(local, pose))
        ij = np.unique(ij[ok], axis=0)
        self.seen[tuple(ij.T)] += 1 if self.last is not None else SURE
        self.last = tuple(pose)


class Frames:
    """Trecerea între locul adevărat (simularea, senzorii) și cel în care se crede robotul (harta, drumul lui)."""

    def __init__(self):
        self.true = self.own = (0.0, 0.0, 0.0)

    def set(self, true, own):
        self.true, self.own = tuple(map(float, true)), tuple(map(float, own))

    def _move(self, p, a, b):
        p = np.array(p, float)
        t = b[2] - a[2]
        c, s = math.cos(t), math.sin(t)
        d = p[..., :2] - (a[0], a[1])
        p[..., 0], p[..., 1] = b[0] + c * d[..., 0] - s * d[..., 1], b[1] + s * d[..., 0] + c * d[..., 1]
        return p

    def to_own(self, p) -> np.ndarray:
        return self._move(p, self.true, self.own)

    def to_true(self, p) -> np.ndarray:
        return self._move(p, self.own, self.true)

    @property
    def turn(self) -> float:
        """Cu cât trebuie rotită o direcție adevărată ca să fie în reperul robotului."""
        return self.own[2] - self.true[2]


class OwnSensors:
    """Senzorii, văzuți de programul de căutare: el le dă poziția lui, măsurătoarea se face din locul adevărat."""

    def __init__(self, sensors, frames: Frames):
        self._s, self._f = sensors, frames

    def __getattr__(self, name):
        return getattr(self._s, name)

    def reply(self, pos, yaw, body, seconds):
        return self._s.reply(tuple(self._f.to_true(pos)), yaw - self._f.turn, body, seconds)

    def chest(self, pos, where, t):
        return self._s.chest(tuple(self._f.to_true(pos)), self._f.to_true(where), t)

    def breath_sound(self, body, where, seconds):
        self._s.breath_sound(body, self._f.to_true(where), seconds)

    def overhead(self, pos):
        return self._s.overhead(tuple(self._f.to_true(pos)))
