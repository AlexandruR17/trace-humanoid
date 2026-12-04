"""Scena de misiune TRACE: clădirea prăbușită, parcursă cu cele trei politici (fără antrenament)."""
import gymnasium as gym

gym.register(
    id="TRACE-G1-Mission",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.mission_env_cfg:TraceG1MissionEnvCfg"},
)
