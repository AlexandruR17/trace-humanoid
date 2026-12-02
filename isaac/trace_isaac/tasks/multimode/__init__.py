"""Locomoție multi-mod pentru G1: mers / ghemuit sub tavane joase, cu comandă de înălțime a bazinului."""
import gymnasium as gym

from . import agents

gym.register(
    id="TRACE-G1-MultiMode",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.multimode_env_cfg:TraceG1MultiModeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}:TraceG1MultiModePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
