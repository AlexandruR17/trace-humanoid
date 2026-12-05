"""Verifică dacă un task TRACE se poate crea și rula câțiva pași; afișează eroarea completă dacă nu.

Rulare (din C:\\dev\\IsaacLab):
    uv run --extra isaacsim python C:\\dev\\trace-humanoid\\isaac\\scripts\\check_task.py --task TRACE-G1-Crawl physics=isaacsim_physx
"""
import argparse
import sys
import traceback

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

parser = argparse.ArgumentParser(description="Verificare task TRACE.")
parser.add_argument("--task", default="TRACE-G1-Crawl")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=50)
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()


def main():
    import torch

    from isaaclab_tasks.utils import parse_env_cfg

    import trace_isaac.tasks  # noqa: F401

    print(f"[CHECK] task {args_cli.task}, {args_cli.num_envs} medii", flush=True)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides)
    print("[CHECK] configurația s-a încărcat", flush=True)
    with launch_simulation(env_cfg, args_cli):
        env = instantiate(env_cfg)
        print("[CHECK] mediul s-a creat", flush=True)
        env.reset()
        act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        for _ in range(args_cli.steps):
            env.step(act)
        print(f"[CHECK] OK: {args_cli.steps} pași fără erori", flush=True)
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:  # noqa: BLE001
        print("[CHECK] EROARE:", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
