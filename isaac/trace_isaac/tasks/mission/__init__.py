"""Scena de misiune TRACE (fără antrenament): cartierul cu blocul prăbușit și coridorul simplu de test."""
import gymnasium as gym

gym.register(
    id="TRACE-G1-Mission",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.mission_env_cfg:TraceG1MissionEnvCfg"},
)
gym.register(
    id="TRACE-G1-Mission-Corridor",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.mission_env_cfg:TraceG1MissionCorridorEnvCfg"},
)
