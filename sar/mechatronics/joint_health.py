"""Motoarele și bateria robotului, calculate din cuplurile și vitezele reale ale articulațiilor.

Folosește `motor_thermal` (curent, pierderi, temperatura bobinajului) și `battery` (putere, tensiune, autonomie). Parametrii
motoarelor și ai bateriei sunt estimați, nu din foi de catalog.
"""
from __future__ import annotations

import numpy as np

from .battery import BatteryModel
from .motor_thermal import G1_MOTOR_GROUPS, JointThermalModel

RULES = (("hip_pitch", "leg_hip"), ("hip_yaw", "leg_hip"), ("hip_roll", "leg_large"), ("knee", "leg_large"), ("ankle", "ankle"),
         ("torso", "waist"), ("waist", "waist"), ("shoulder", "arm"), ("elbow", "arm"))
WORDS = {"hip_pitch": "șold, tangaj", "hip_yaw": "șold, rotire", "hip_roll": "șold, lateral", "knee": "genunchi", "ankle_pitch": "gleznă, tangaj",
         "ankle_roll": "gleznă, ruliu", "torso": "trunchi", "shoulder_pitch": "umăr, tangaj", "shoulder_roll": "umăr, lateral",
         "shoulder_yaw": "umăr, rotire", "elbow_pitch": "cot, tangaj", "elbow_roll": "cot, ruliu"}
WARM = 70.0  # [°C] de aici robotul anunță


def readable(joint: str) -> str:
    side = " stânga" if joint.startswith("left_") else " dreapta" if joint.startswith("right_") else ""
    key = joint.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
    return (WORDS.get(key, key) + side).capitalize()


class JointHealth:
    def __init__(self, joint_names, soc: float = 0.92, ambient: float = 12.0, start: float = 32.0):
        found = [(i, n, next((g for key, g in RULES if key in n), None)) for i, n in enumerate(joint_names)]
        found = [f for f in found if f[2]]  # degetele au motoare mici, nu contează la bilanț
        self.index, self.names = np.array([f[0] for f in found]), [f[1] for f in found]
        self.thermal = JointThermalModel([G1_MOTOR_GROUPS[f[2]] for f in found], ambient)
        self.thermal.t_w[:] = self.thermal.t_h[:] = start  # robotul a mers deja puțin înainte
        self.battery = BatteryModel(soc=soc)
        self.tau, self.power = np.zeros(len(found)), self.battery.p.base_power

    def step(self, torque, velocity, dt: float) -> float:
        """Întoarce cât din viteza cerută mai permite (1 = tot)."""
        self.tau = np.asarray(torque, float)[self.index]
        factor = self.thermal.step(self.tau, dt)
        p = self.battery.electrical_power(self.tau, np.asarray(velocity, float)[self.index], self.thermal.p_cu)
        self.battery.step(p, dt)
        self.power += (p - self.power) * min(dt / 1.0, 1.0)  # media pe o secundă
        return 0.5 + 0.5 * float(np.min(factor))

    @property
    def hottest(self) -> int:
        return int(np.argmax(self.thermal.t_w))

    def minutes_left(self, average: float) -> float:
        return self.battery.time_left_s(average) / 60.0
