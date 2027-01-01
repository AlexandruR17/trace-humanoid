"""Unde crede robotul că este, fără GPS: filtru Kalman extins peste IMU și encodere.

Starea: poziția, viteza, direcția și deriva giroscopului. IMU-ul prezice, encoderele corectează: cât timp o talpă stă pe sol,
viteza corpului este opusul vitezei tălpii față de corp, calculată din unghiurile articulațiilor. Când robotul stă pe loc,
giroscopul trebuie să arate zero, deci ce arată este chiar deriva lui.

Pentru comparație merg în paralel și cele două metode simple: doar IMU (integrat de două ori) și doar encodere cu giroscop brut.
"""
from __future__ import annotations

import math

import numpy as np

GYRO_BIAS, GYRO_NOISE = 0.006, 0.004  # [rad/s]
ACC_BIAS, ACC_NOISE = 0.04, 0.08  # [m/s²]
ENC_NOISE = 0.03  # [m/s]


def turn(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Localization:
    def __init__(self, x: float, y: float, yaw: float, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.gyro_bias = GYRO_BIAS * self.rng.choice([-1, 1]) * self.rng.uniform(0.7, 1.0)
        self.acc_bias = self.rng.choice([-1, 1], 2) * ACC_BIAS * self.rng.uniform(0.7, 1.0, 2)
        self.s = np.array([x, y, 0.0, 0.0, yaw, 0.0])
        self.P = np.diag([1e-6, 1e-6, 1e-4, 1e-4, 1e-6, GYRO_BIAS**2])
        self.imu = np.array([x, y, 0.0, 0.0, yaw], float)
        self.enc = np.array([x, y, yaw], float)
        self.true, self.path = np.array([x, y], float), 0.0
        for _ in range(100):  # stă pe loc înainte de start: își măsoară deriva giroscopului
            self._still(self.gyro_bias + self.rng.normal(0, GYRO_NOISE))

    def _fix(self, H, error, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ error
        self.P = (np.eye(6) - K @ H) @ self.P

    def _still(self, gyro: float):
        H = np.zeros((1, 6))
        H[0, 5] = 1
        self._fix(H, np.array([gyro - self.s[5]]), np.array([[GYRO_NOISE**2]]))

    def step(self, dt: float, xy, yaw: float, acc_w, rate: float, encoder_w):
        """`acc_w`, `rate`: adevărul din simulare, din care se fac citirile; `encoder_w`: viteza dedusă din mers (None = în aer)."""
        xy = np.asarray(xy, float)
        self.path += float(np.linalg.norm(xy - self.true))
        self.true = xy
        body = turn(yaw).T
        gyro = rate + self.gyro_bias + self.rng.normal(0, GYRO_NOISE)
        acc = body @ np.asarray(acc_w, float) + self.acc_bias + self.rng.normal(0, ACC_NOISE, 2)
        # doar IMU
        self.imu[:2] += self.imu[2:4] * dt
        self.imu[2:4] += turn(self.imu[4]) @ acc * dt
        self.imu[4] += gyro * dt
        # filtrul: predicție
        R = turn(self.s[4])
        a_w = R @ acc
        F = np.eye(6)
        F[0, 2] = F[1, 3] = dt
        F[2, 4], F[3, 4], F[4, 5] = -a_w[1] * dt, a_w[0] * dt, -dt
        self.s[:2] += self.s[2:4] * dt
        self.s[2:4] += a_w * dt
        self.s[4] += (gyro - self.s[5]) * dt
        q = (ACC_NOISE + ACC_BIAS) ** 2 * dt
        self.P = F @ self.P @ F.T + np.diag([1e-9, 1e-9, q, q, GYRO_NOISE**2 * dt * dt + 1e-10, 1e-12])
        self.enc[2] += gyro * dt
        if encoder_w is None:
            return
        z = body @ np.asarray(encoder_w, float) + self.rng.normal(0, ENC_NOISE, 2)
        self.enc[:2] += turn(self.enc[2]) @ z * dt
        R = turn(self.s[4])
        v = R.T @ self.s[2:4]
        H = np.zeros((2, 6))
        H[:, 2:4] = R.T
        H[:, 4] = (v[1], -v[0])
        self._fix(H, z - v, np.eye(2) * 0.06**2)  # mai mult decât zgomotul encoderelor: talpa se și rostogolește
        if np.linalg.norm(self.s[2:4]) < 0.05 and abs(gyro - self.s[5]) < 0.015:
            self._still(gyro)

    def correct(self, pose, cov):
        """O poziție găsită din altă parte (pereții scanați): (x, y, direcția) și covarianța ei."""
        # encoderele greșesc și sistematic (talpa se rostogolește), nu doar cu zgomot: filtrul trebuie să lase loc corecției
        self.P += np.diag([0.03**2, 0.03**2, 0, 0, 0.006**2, 0])
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 4] = 1
        e = np.asarray(pose, float) - self.s[[0, 1, 4]]
        e[2] = (e[2] + math.pi) % (2 * math.pi) - math.pi
        self._fix(H, e, np.asarray(cov, float))

    def errors(self) -> dict[str, float]:
        """Abaterea față de poziția reală [m]."""
        return {k: float(np.linalg.norm(p[:2] - self.true)) for k, p in (("imu", self.imu), ("encodere", self.enc), ("fuziune", self.s))}

    @property
    def sigma(self) -> float:
        """Cât de sigur se crede filtrul [m], 1σ."""
        return float(math.sqrt(max(self.P[0, 0] + self.P[1, 1], 0.0)))
