"""Model de baterie și bilanț energetic.

Puterea electrică totală:
    P_el = P_baza + sum_j [ max(tau_j * w_j, 0) / (eta_gear * eta_drv) + P_Cu_j ]
                  - eta_regen * sum_j max(-tau_j * w_j, 0)

Tensiune: OCV liniar în SoC, cădere pe rezistența internă.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sar.config import BASE_POWER_W, G, MODES, ROBOT_MASS, Mode


@dataclass
class BatteryParams:
    capacity_wh: float = 486.0   # EST: ~54 V x 9 Ah
    v_full: float = 58.8
    v_empty: float = 46.0
    r_internal: float = 0.08     # Ohm
    eta_driver: float = 0.95
    eta_gear: float = 0.90
    eta_regen: float = 0.0       # fracție din puterea negativă recuperată
    base_power: float = BASE_POWER_W


class BatteryModel:
    def __init__(self, params: BatteryParams | None = None, soc: float = 1.0):
        self.p = params or BatteryParams()
        self.soc = soc
        self.energy_used_wh = 0.0
        self.last_power = 0.0

    @property
    def energy_left_wh(self) -> float:
        return self.soc * self.p.capacity_wh

    def ocv(self) -> float:
        return self.p.v_empty + self.soc * (self.p.v_full - self.p.v_empty)

    def electrical_power(self, tau, omega, p_copper) -> float:
        p_mech = np.asarray(tau) * np.asarray(omega)
        p_pos = np.clip(p_mech, 0.0, None).sum() / (self.p.eta_gear * self.p.eta_driver)
        p_neg = np.clip(-p_mech, 0.0, None).sum()
        return float(self.p.base_power + p_pos + np.sum(p_copper) - self.p.eta_regen * p_neg)

    def step(self, power_w: float, dt: float) -> None:
        self.last_power = power_w
        e_wh = power_w * dt / 3600.0
        self.energy_used_wh += e_wh
        self.soc = max(0.0, self.soc - e_wh / self.p.capacity_wh)

    def terminal_voltage(self) -> float:
        v = self.ocv()
        i = self.last_power / max(v, 1e-6)
        return v - i * self.p.r_internal

    def time_left_s(self, avg_power_w: float) -> float:
        return self.energy_left_wh * 3600.0 / max(avg_power_w, 1e-6)


def locomotion_energy_wh(distance_m: float, mode: Mode = Mode.WALK) -> float:
    """Energia necesară pentru o distanță, din costul de transport al modului + puterea de bază."""
    spec = MODES[mode]
    e_mech = spec.cost_of_transport * ROBOT_MASS * G * distance_m
    e_base = BASE_POWER_W * distance_m / spec.max_speed
    return (e_mech + e_base) / 3600.0
