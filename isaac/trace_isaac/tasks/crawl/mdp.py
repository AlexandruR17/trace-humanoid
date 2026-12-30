"""Termeni MDP pentru târâre.

Când robotul stă pe burtă, axa x a bazinului (înainte) arată în jos, deci comenzile de viteză obișnuite
(în cadrul bazinului / cadrul de yaw) nu mai au sens. Folosim un „cadru de târâre”:
  - înainte = direcția capului = axa z a trunchiului proiectată pe orizontală;
  - stânga = înainte rotit cu +90° în jurul verticalei.
Plafonul este virtual (o înălțime maximă): orice punct urmărit al corpului peste el e penalizat.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

HEAD_OFFSET = 0.45  # distanța aproximativă de la originea torso_link până în creștetul capului, de-a lungul axei z [m]


def _axis_w(q: torch.Tensor, axis: int) -> torch.Tensor:
    v = torch.zeros(q.shape[0], 3, device=q.device)
    v[:, axis] = 1.0
    return math_utils.quat_apply(q, v)


def _torso_quat(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.body_quat_w.torch[:, asset_cfg.body_ids[0]]


def crawl_frame_velocity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Viteza bazinului (vx, vy) în cadrul de târâre. asset_cfg.body_names = trunchiul."""
    asset = env.scene[asset_cfg.name]
    up = _axis_w(_torso_quat(env, asset_cfg), 2)[:, :2]
    fwd = up / up.norm(dim=1, keepdim=True).clamp(min=1e-3)
    left = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=1)
    v = asset.data.root_lin_vel_w.torch[:, :2]
    return torch.stack([(v * fwd).sum(dim=1), (v * left).sum(dim=1)], dim=1)


def highest_point(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Cel mai înalt dintre: bazin, originea trunchiului și creștetul capului (estimat), față de sol."""
    asset = env.scene[asset_cfg.name]
    ground = env.scene.env_origins[:, 2]
    torso_pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids[0]]
    head = torso_pos + HEAD_OFFSET * _axis_w(_torso_quat(env, asset_cfg), 2)
    z = torch.stack([asset.data.root_pos_w.torch[:, 2], torso_pos[:, 2], head[:, 2]], dim=1)
    return z.max(dim=1).values - ground


# --- recompense -----------------------------------------------------------------------
def track_crawl_lin_vel_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """exp(-|v_cmd - v|^2 / std^2), cu v în cadrul de târâre."""
    v = crawl_frame_velocity(env, asset_cfg)
    err = torch.sum(torch.square(env.command_manager.get_command(command_name)[:, :2] - v), dim=1)
    return torch.exp(-err / std**2)


def ceiling_violation(env: ManagerBasedRLEnv, ceiling: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Cât trece cel mai înalt punct al corpului peste plafonul virtual [m] (0 dacă e sub)."""
    return (highest_point(env, asset_cfg) - ceiling).clamp(min=0.0)


def chest_down(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """1 când pieptul (axa x a trunchiului) e orientat în jos, 0 când e orizontal sau în sus."""
    return (-_axis_w(_torso_quat(env, asset_cfg), 0)[:, 2]).clamp(min=0.0)


# --- v2: corpul ridicat de pe sol (în patru labe), picioarele jos --------------------------
def torso_lift(env: ManagerBasedRLEnv, low: float, high: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """0 când trunchiul stă pe sol (h <= low), 1 când e ridicat în patru labe (h >= high); liniar între."""
    h = env.scene[asset_cfg.name].data.body_pos_w.torch[:, asset_cfg.body_ids[0], 2] - env.scene.env_origins[:, 2]
    return ((h - low) / (high - low)).clamp(0.0, 1.0)


def body_height_excess(env: ManagerBasedRLEnv, max_height: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Suma depășirilor de înălțime [m] pentru corpurile date (de ex. gleznele ridicate în aer)."""
    h = env.scene[asset_cfg.name].data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    return (h - max_height).clamp(min=0.0).sum(dim=1)


# --- v5: postură de patru labe (mâini + genunchi), cu umerii și capul sus ------------------
SHOULDER_OFFSET = 0.30  # distanța aproximativă de la originea torso_link până la umeri, de-a lungul axei z [m]


def torso_point_height(env: ManagerBasedRLEnv, offset: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Înălțimea față de sol a unui punct aflat la `offset` m pe axa z a trunchiului (umeri, cap)."""
    asset = env.scene[asset_cfg.name]
    p = asset.data.body_pos_w.torch[:, asset_cfg.body_ids[0]] + offset * _axis_w(_torso_quat(env, asset_cfg), 2)
    return p[:, 2] - env.scene.env_origins[:, 2]


def shoulders_lift(env: ManagerBasedRLEnv, low: float, high: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """0 când umerii sunt pe sol (h <= low), 1 când sunt sus, sprijiniți pe brațe (h >= high); liniar între."""
    h = torso_point_height(env, SHOULDER_OFFSET, asset_cfg)
    return ((h - low) / (high - low)).clamp(0.0, 1.0)


def head_below_waist(env: ManagerBasedRLEnv, tolerance: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Cât sunt umerii sub talie [m], peste o toleranță: penalizează postura „fundul sus, capul jos”."""
    waist = torso_point_height(env, 0.0, asset_cfg)
    shoulders = torso_point_height(env, SHOULDER_OFFSET, asset_cfg)
    return (waist - shoulders - tolerance).clamp(min=0.0)


def head_clearance(env: ManagerBasedRLEnv, min_height: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Cât coboară creștetul capului (estimat) sub `min_height` [m]: capul nu are voie să atingă solul."""
    return (min_height - torso_point_height(env, HEAD_OFFSET, asset_cfg)).clamp(min=0.0)



# --- v6: fără căderi pe spate la coborârea din picioare ------------------------------------
def chest_up(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """1 când pieptul (axa x a trunchiului) e orientat în sus (pe spate), 0 când e orizontal sau în jos."""
    return _axis_w(_torso_quat(env, asset_cfg), 0)[:, 2].clamp(min=0.0)


# --- v7: genunchii jos, cu un semnal continuu (contactul singur e prea rar ca să fie învățat) -------
def knees_low(env: ManagerBasedRLEnv, low: float, high: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Media pe genunchi: 1 când genunchiul e la sol (h <= low), 0 când e sus (h >= high); liniar între.

    Spre deosebire de contactul cu solul (0 sau 1), recompensa crește cu fiecare centimetru coborât,
    deci politica află în ce direcție să-și ducă genunchii chiar înainte să-i pună jos.
    """
    h = env.scene[asset_cfg.name].data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    return ((high - h) / (high - low)).clamp(0.0, 1.0).mean(dim=1)


# --- v8: mersul trebuie să aducă mai mult decât statul pe loc -------------------------------
def crawl_progress(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Fracția din viteza înainte comandată care e atinsă: 0 pe loc, 1 la viteza cerută, negativ înapoi.

    `track_crawl_lin_vel_exp` dă multe puncte și pe loc, la comenzi mici. Aici statul pe loc dă exact 0.
    """
    cmd = env.command_manager.get_command(command_name)[:, 0]
    v = crawl_frame_velocity(env, asset_cfg)[:, 0]
    return torch.where(cmd > 0.05, (v / cmd.clamp(min=0.05)).clamp(-1.0, 1.0), torch.zeros_like(v))


def turn_progress(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Fracția din viteza de rotire comandată (în jurul verticalei) care e atinsă; 0 la comenzi sub 0.1 rad/s."""
    cmd = env.command_manager.get_command(command_name)[:, 2]
    wz = env.scene[asset_cfg.name].data.root_ang_vel_w.torch[:, 2]
    ratio = (wz * torch.sign(cmd) / cmd.abs().clamp(min=0.1)).clamp(-1.0, 1.0)
    return torch.where(cmd.abs() > 0.1, ratio, torch.zeros_like(wz))


def pelvis_overspeed(env: ManagerBasedRLEnv, max_speed: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Cât trece viteza bazinului peste `max_speed` [m/s]: fără aruncări la coborârea în patru labe."""
    return (env.scene[asset_cfg.name].data.root_lin_vel_w.torch.norm(dim=1) - max_speed).clamp(min=0.0)
