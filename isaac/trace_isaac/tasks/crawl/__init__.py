"""Târâre pentru G1: robotul se deplasează pe burtă / în patru labe sub un plafon jos, după comanda de viteză."""
import gymnasium as gym

from . import agents

gym.register(
    id="TRACE-G1-Crawl",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.crawl_env_cfg:TraceG1CrawlEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}:TraceG1CrawlPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
