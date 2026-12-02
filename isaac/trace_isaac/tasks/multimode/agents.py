"""Configurația PPO (RSL-RL): aceeași rețea ca G1 rough, alt experiment."""
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg


@configclass
class TraceG1MultiModePPORunnerCfg(G1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 3000
        self.experiment_name = "trace_g1_multimode"
