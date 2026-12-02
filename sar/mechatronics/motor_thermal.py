"""Model electro-termic al motoarelor din articulații.

Pentru fiecare articulație:
    I      = tau / (Kt * N * eta_gear)          curentul motorului
    R(T)   = R25 * (1 + alpha_Cu * (T_w - 25))  rezistența bobinajului crește cu temperatura
    P_Cu   = I^2 * R(T)                          pierderi Joule

Model termic cu două noduri (bobinaj w, carcasă h):
    C_w dT_w/dt = P_Cu - (T_w - T_h) / R_wh
    C_h dT_h/dt = (T_w - T_h) / R_wh - (T_h - T_amb) / R_ha

Protecție (derating): între T_warn și T_max, cuplul admis scade liniar de la 100% la 0%.

Operațiile folosesc doar aritmetică și .clip(), deci merg și cu numpy, și cu
tensori torch (pentru integrarea în Isaac Lab, pe GPU, pentru mii de medii).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALPHA_CU = 0.00393  # 1/K, coeficientul de temperatură al cuprului


@dataclass(frozen=True)
class MotorParams:
    name: str
    peak_torque: float   # Nm, la ieșirea reductorului
    kt: float            # Nm/A, la arborele motorului
    gear_ratio: float
    resistance: float    # Ohm, la 25 °C
    r_th_wh: float       # K/W, bobinaj -> carcasă
    r_th_ha: float       # K/W, carcasă -> mediu
    c_th_w: float        # J/K, bobinaj
    c_th_h: float        # J/K, carcasă
    gear_eff: float = 0.90
    t_warn: float = 90.0   # °C
    t_max: float = 120.0   # °C

    def continuous_torque(self, t_amb: float = 25.0) -> float:
        """Cuplul continuu care aduce bobinajul exact la t_max în regim staționar."""
        r_hot = self.resistance * (1 + ALPHA_CU * (self.t_max - 25.0))
        p_allowed = (self.t_max - t_amb) / (self.r_th_wh + self.r_th_ha)
        i_cont = (p_allowed / r_hot) ** 0.5
        return i_cont * self.kt * self.gear_ratio * self.gear_eff


# Grupuri de motoare pentru G1. Valori estimative (EST), alese plauzibil pentru
# actuatoare cu reductor planetar. Se pot calibra dacă găsești datasheet-ul.
G1_MOTOR_GROUPS = {
    #                         name        peak   kt    N    R25   Rwh  Rha  Cw     Ch
    "leg_large": MotorParams("leg_large", 139.0, 0.25, 15.0, 0.10, 0.6, 2.0, 120.0, 450.0),
    "leg_hip":   MotorParams("leg_hip",    88.0, 0.20, 14.0, 0.12, 0.7, 2.2,  90.0, 380.0),
    "ankle":     MotorParams("ankle",      50.0, 0.15, 10.0, 0.12, 0.8, 2.5,  70.0, 300.0),
    "waist":     MotorParams("waist",      88.0, 0.20, 14.0, 0.12, 0.7, 2.2,  90.0, 380.0),
    "arm":       MotorParams("arm",        25.0, 0.10, 10.0, 0.18, 1.0, 3.0,  50.0, 200.0),
}


class JointThermalModel:
    """Model vectorizat pentru N articulații (și opțional B medii paralele: forma (B, N))."""

    def __init__(self, motors: list[MotorParams], t_amb: float = 25.0, substeps: int = 1):
        self.motors = motors
        self.names = [m.name for m in motors]
        p = lambda attr: np.array([getattr(m, attr) for m in motors], dtype=float)
        self.kt, self.n, self.eta = p("kt"), p("gear_ratio"), p("gear_eff")
        self.r25, self.peak = p("resistance"), p("peak_torque")
        self.r_wh, self.r_ha = p("r_th_wh"), p("r_th_ha")
        self.c_w, self.c_h = p("c_th_w"), p("c_th_h")
        self.t_warn, self.t_max = p("t_warn"), p("t_max")
        self.substeps = substeps
        self.reset(t_amb)

    def reset(self, t_amb: float = 25.0, batch_shape: tuple = ()):
        shape = batch_shape + (len(self.motors),)
        self.t_amb = t_amb
        self.t_w = np.full(shape, t_amb, dtype=float)
        self.t_h = np.full(shape, t_amb, dtype=float)
        self.p_cu = np.zeros(shape)
        self.current = np.zeros(shape)

    def motor_current(self, tau):
        return tau / (self.kt * self.n * self.eta)

    def step(self, tau, dt: float, t_amb: float | None = None):
        """Avansează modelul cu dt secunde pentru cuplurile date (Nm). Returnează factorul de derating."""
        if t_amb is not None:
            self.t_amb = t_amb
        self.current = self.motor_current(tau)
        h = dt / self.substeps
        for _ in range(self.substeps):
            r = self.r25 * (1 + ALPHA_CU * (self.t_w - 25.0))
            self.p_cu = self.current ** 2 * r
            q_wh = (self.t_w - self.t_h) / self.r_wh
            q_ha = (self.t_h - self.t_amb) / self.r_ha
            self.t_w = self.t_w + h * (self.p_cu - q_wh) / self.c_w
            self.t_h = self.t_h + h * (q_wh - q_ha) / self.c_h
        return self.derate_factor()

    def derate_factor(self):
        """1.0 sub t_warn, scade liniar la 0.0 la t_max."""
        return (1.0 - (self.t_w - self.t_warn) / (self.t_max - self.t_warn)).clip(0.0, 1.0)

    def torque_limit(self):
        return self.peak * self.derate_factor()


def g1_leg_and_arm_motors() -> list[MotorParams]:
    """Lista de motoare pentru G1 (29 DoF), în ordinea grupurilor. Folosită în demo și teste.

    Ordinea exactă a articulațiilor din Isaac Lab se mapează în săptămâna 3
    după numele din G1_CFG (regex pe "hip", "knee", "ankle", "waist", "shoulder", ...).
    """
    g = G1_MOTOR_GROUPS
    per_leg = [g["leg_hip"], g["leg_hip"], g["leg_large"], g["leg_large"], g["ankle"], g["ankle"]]
    per_arm = [g["arm"]] * 7
    return per_leg * 2 + [g["waist"]] * 3 + per_arm * 2
