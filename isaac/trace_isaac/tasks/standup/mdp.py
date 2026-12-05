"""Termeni MDP pentru ridicarea de jos: resetare în poziție căzută și recompensele de ridicare."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

STAND_HEIGHT = 0.74  # înălțimea nominală a bazinului G1 în picioare [m]


# --- resetare ----------------------------------------------------------------------
def reset_fallen(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    stand_prob: float = 0.1,
    drop_height_range: tuple[float, float] = (0.35, 0.50),
    tilt_noise: float = 0.4,
    side_noise: float = 0.8,
    prone_prob: float = 0.5,
    stand_speed_range: tuple[float, float] = (0.0, 0.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Așază robotul căzut: pe burtă sau pe spate (pitch ±90°), cu înclinare laterală și yaw aleatoare.

    Bazinul pornește de la `drop_height_range` deasupra solului și robotul cade în prima secundă,
    deci poziția finală de pe sol e naturală. O fracțiune `stand_prob` pornește în picioare,
    ca politica să învețe și să rămână ridicată. `prone_prob` = probabilitatea de a cădea pe burtă.
    Roboții porniți în picioare primesc o viteză înainte din `stand_speed_range` [m/s] (ca un robot care
    tocmai mergea).
    """
    asset = env.scene[asset_cfg.name]
    if isinstance(env_ids, slice):  # la primul reset Isaac Lab trimite slice(None) = toate mediile
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)[env_ids]
    n = len(env_ids)
    if n == 0:
        return
    dev = asset.device
    pose = asset.data.default_root_pose.torch[env_ids].clone()

    side = torch.where(torch.rand(n, device=dev) < prone_prob, 1.0, -1.0)  # +1 pe burtă, -1 pe spate
    pitch = side * math.pi / 2 + (torch.rand(n, device=dev) * 2 - 1) * tilt_noise
    roll = (torch.rand(n, device=dev) * 2 - 1) * side_noise
    yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
    z = drop_height_range[0] + torch.rand(n, device=dev) * (drop_height_range[1] - drop_height_range[0])

    standing = torch.rand(n, device=dev) < stand_prob
    pitch = torch.where(standing, torch.zeros_like(pitch), pitch)
    roll = torch.where(standing, torch.zeros_like(roll), roll)
    z = torch.where(standing, torch.full_like(z, pose[0, 2].item()), z)

    pos = env.scene.env_origins[env_ids].clone()
    pos[:, 2] += z
    quat = math_utils.quat_mul(pose[:, 3:7], math_utils.quat_from_euler_xyz(roll, pitch, yaw))
    asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    vel = torch.zeros_like(asset.data.default_root_vel.torch[env_ids])
    speed = stand_speed_range[0] + torch.rand(n, device=dev) * (stand_speed_range[1] - stand_speed_range[0])
    speed = torch.where(standing, speed, torch.zeros_like(speed))
    vel[:, 0] = speed * torch.cos(yaw)
    vel[:, 1] = speed * torch.sin(yaw)
    asset.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)


# --- utilitare ---------------------------------------------------------------------
def _pelvis_height(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]


def _uprightness(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """0 = cu capul în jos, 0.5 = culcat, 1 = vertical (pe baza gravitației proiectate a bazinului)."""
    g_z = env.scene[asset_cfg.name].data.projected_gravity_b.torch[:, 2]
    return (1.0 - g_z) / 2.0


def _torso_uprightness(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """La fel, dar pentru trunchi (corpul dat în asset_cfg.body_names)."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.body_quat_w.torch[:, asset_cfg.body_ids[0]]
    g = torch.zeros(q.shape[0], 3, device=q.device)
    g[:, 2] = -1.0
    g_z = math_utils.quat_apply_inverse(q, g)[:, 2]
    return (1.0 - g_z) / 2.0


def is_standing(
    env: ManagerBasedRLEnv,
    min_height: float = 0.62,
    min_upright: float = 0.95,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return (_pelvis_height(env, asset_cfg) > min_height) & (_uprightness(env, asset_cfg) > min_upright)


# --- recompense --------------------------------------------------------------------
def pelvis_height_progress(
    env: ManagerBasedRLEnv,
    min_height: float = 0.15,
    target_height: float = STAND_HEIGHT,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """0 culcat -> 1 la înălțimea de stat în picioare (liniar)."""
    h = _pelvis_height(env, asset_cfg)
    return ((h - min_height) / (target_height - min_height)).clamp(0.0, 1.0)


def pelvis_upright(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return _uprightness(env, asset_cfg)


def torso_upright(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="torso_link")
) -> torch.Tensor:
    """Trunchi vertical; ponderat cu înălțimea, ca să nu fie recompensat robotul așezat."""
    return _torso_uprightness(env, asset_cfg) * pelvis_height_progress(env)


def standing_bonus(env: ManagerBasedRLEnv, min_height: float = 0.62, min_upright: float = 0.95) -> torch.Tensor:
    return is_standing(env, min_height, min_upright).float()


def standing_still_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalizare pe viteza bazinului (orizontală + rotație), doar după ce robotul s-a ridicat."""
    asset = env.scene[asset_cfg.name]
    v = asset.data.root_lin_vel_b.torch[:, :2].square().sum(dim=1)
    w = asset.data.root_ang_vel_b.torch.square().sum(dim=1)
    return (v + 0.2 * w) * is_standing(env).float()


# --- v2: postură după ridicare și anti-săritură ------------------------------------
def joint_deviation_l1_standing(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Abaterea articulațiilor de la poziția implicită, numai după ce robotul e în picioare.

    În timpul ridicării brațele și picioarele sunt libere; după aceea trebuie să revină la postura normală.
    """
    asset = env.scene[asset_cfg.name]
    dev = asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    return dev.abs().sum(dim=1) * is_standing(env).float()


def vertical_overspeed_l2(
    env: ManagerBasedRLEnv, max_speed: float = 0.8, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalizează viteza verticală a bazinului peste `max_speed` [m/s] (în sus sau în jos): fără sărituri."""
    vz = env.scene[asset_cfg.name].data.root_lin_vel_w.torch[:, 2]
    return (vz.abs() - max_speed).clamp(min=0.0).square()
