"""Termeni MDP proprii TRACE: comanda de înălțime a bazinului, scanarea tavanului, recompensa de înălțime."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# --- utilitare -------------------------------------------------------------------
def ground_height(env: ManagerBasedRLEnv, sensor_name: str = "height_scanner") -> torch.Tensor:
    """Înălțimea medie a solului sub robot (doar razele care au lovit ceva)."""
    z = env.scene.sensors[sensor_name].data.ray_hits_w.torch[..., 2]
    ok = torch.isfinite(z)
    return torch.where(ok, z, torch.zeros_like(z)).sum(dim=1) / ok.sum(dim=1).clamp(min=1)


def ceiling_clearance(
    env: ManagerBasedRLEnv, ceiling_sensor: str = "ceiling_scanner", ground_sensor: str = "height_scanner"
) -> torch.Tensor:
    """Spațiul liber minim (sol -> tavan) în zona din fața robotului; inf dacă nu e tavan."""
    hz = env.scene.sensors[ceiling_sensor].data.ray_hits_w.torch[..., 2]
    hz = torch.where(torch.isfinite(hz), hz, torch.full_like(hz, float("inf")))
    return hz.min(dim=1).values - ground_height(env, ground_sensor)


# --- comanda de înălțime -------------------------------------------------------------
class BaseHeightCommand(CommandTerm):
    """Înălțimea bazinului față de sol [m].

    Se eșantionează o înălțime (jumătate din medii: nominală, restul: uniform între ghemuit și picioare),
    apoi se limitează după tavanul văzut în față, exact cum face planificatorul TRACE la rulare:
    spațiu 1.00 m -> 0.52 m (ghemuit), 1.45 m -> 0.74 m (mers), interpolare liniară între ele.
    """

    cfg: BaseHeightCommandCfg

    def __init__(self, cfg: BaseHeightCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.h_sampled = torch.full((self.num_envs,), cfg.nominal_height, device=self.device)
        self.h_cmd = torch.full((self.num_envs, 1), cfg.nominal_height, device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["height_cmd"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return f"BaseHeightCommand: range={self.cfg.height_range}, nominal={self.cfg.nominal_height}"

    @property
    def command(self) -> torch.Tensor:
        return self.h_cmd

    def _resample_command(self, env_ids: Sequence[int] | slice):
        n = self.h_sampled[env_ids].shape[0]
        h = torch.empty(n, device=self.device).uniform_(*self.cfg.height_range)
        nominal = torch.rand(n, device=self.device) < self.cfg.rel_nominal_envs
        self.h_sampled[env_ids] = torch.where(nominal, torch.full_like(h, self.cfg.nominal_height), h)

    def _update_command(self):
        h = self.h_sampled
        if self.cfg.ceiling_sensor_name is not None:
            c = ceiling_clearance(self._env, self.cfg.ceiling_sensor_name, self.cfg.ground_sensor_name)
            (c0, h0), (c1, h1) = self.cfg.clearance_to_height
            h_max = h0 + (c.clamp(max=10.0) - c0) * (h1 - h0) / (c1 - c0)
            h = torch.minimum(h, h_max.clamp(self.cfg.height_range[0], self.cfg.nominal_height))
        self.h_cmd[:, 0] = h

    def _update_metrics(self):
        rel = self.robot.data.root_pos_w.torch[:, 2] - ground_height(self._env, self.cfg.ground_sensor_name)
        self.metrics["error_height"] = torch.abs(rel - self.h_cmd[:, 0])
        self.metrics["height_cmd"] = self.h_cmd[:, 0].clone()


@configclass
class BaseHeightCommandCfg(CommandTermCfg):
    class_type: type | str = "{DIR}.mdp:BaseHeightCommand"
    asset_name: str = MISSING
    resampling_time_range: tuple[float, float] = (4.0, 8.0)
    height_range: tuple[float, float] = (0.50, 0.74)
    nominal_height: float = 0.74
    rel_nominal_envs: float = 0.5
    ceiling_sensor_name: str | None = "ceiling_scanner"
    ground_sensor_name: str = "height_scanner"
    clearance_to_height: tuple = ((1.00, 0.52), (1.45, 0.74))


# --- observații ----------------------------------------------------------------------
def ceiling_scan(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, max_clearance: float = 2.0) -> torch.Tensor:
    """Distanța de la senzor (pe trunchi) până la tavan, pe o grilă în fața robotului; max_clearance = fără tavan."""
    sensor = env.scene.sensors[sensor_cfg.name]
    d = sensor.data.ray_hits_w.torch[..., 2] - sensor.data.pos_w.torch[:, 2].unsqueeze(1)
    d = torch.where(torch.isfinite(d), d, torch.full_like(d, max_clearance))
    return d.clamp(0.0, max_clearance)


# --- recompense -----------------------------------------------------------------------
def track_base_height_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "base_height",
    std: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ground_sensor: str = "height_scanner",
) -> torch.Tensor:
    """exp(-(h - h_cmd)^2 / std^2), cu h = înălțimea bazinului față de sol."""
    asset = env.scene[asset_cfg.name]
    rel = asset.data.root_pos_w.torch[:, 2] - ground_height(env, ground_sensor)
    target = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(-torch.square(rel - target) / std**2)
