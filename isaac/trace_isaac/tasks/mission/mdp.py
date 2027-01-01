"""Termeni MDP pentru scena de misiune: comandă de viteză setată din script și plasarea victimei."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ManualVelocityCommand(CommandTerm):
    """Comandă (vx, vy, wz) scrisă din exterior de automatul de misiune, cu `set()`. Nu se re-eșantionează."""

    cfg: ManualVelocityCommandCfg

    def __init__(self, cfg: ManualVelocityCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.vel_command = torch.zeros(self.num_envs, 3, device=self.device)

    def __str__(self) -> str:
        return "ManualVelocityCommand (setată de scriptul de misiune)"

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command

    def set(self, vx: float, vy: float, wz: float):
        self.vel_command[:, 0] = vx
        self.vel_command[:, 1] = vy
        self.vel_command[:, 2] = wz

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int] | slice):
        pass

    def _update_command(self):
        pass


@configclass
class ManualVelocityCommandCfg(CommandTermCfg):
    class_type: type | str = "{DIR}.mdp:ManualVelocityCommand"
    resampling_time_range: tuple[float, float] = (1.0e6, 1.0e6)


def place_relative_to_origin(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    offset: tuple[float, float, float],
    asset_cfg: SceneEntityCfg,
    yaw: float = 0.0,
):
    """Pune un obiect rigid la `offset` față de originea mediului (originea = punctul de start din scenă)."""
    asset = env.scene[asset_cfg.name]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)[env_ids]
    if len(env_ids) == 0:
        return
    pose = asset.data.default_root_pose.torch[env_ids].clone()
    pose[:, :3] = env.scene.env_origins[env_ids] + torch.tensor(offset, device=asset.device)
    if yaw:
        import isaaclab.utils.math as math_utils  # noqa: PLC0415

        a = torch.full((len(env_ids),), yaw, device=asset.device)
        pose[:, 3:7] = math_utils.quat_from_euler_xyz(torch.zeros_like(a), torch.zeros_like(a), a)
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
