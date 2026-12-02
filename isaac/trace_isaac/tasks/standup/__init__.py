"""Ridicare de jos pentru G1: robotul pornește căzut (pe burtă, pe spate sau pe o parte) și trebuie să ajungă în picioare."""
import gymnasium as gym

from . import agents

gym.register(
    id="TRACE-G1-StandUp",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.standup_env_cfg:TraceG1StandUpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}:TraceG1StandUpPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
