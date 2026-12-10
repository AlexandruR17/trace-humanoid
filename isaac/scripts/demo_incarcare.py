"""DEMO: ecran de încărcare care imită pornirea unui antrenament Isaac Lab. NU antrenează nimic.

Nu pornește Isaac Sim, nu folosește placa video și nu scrie nimic pe disc. Afișează doar antetul și o bară
de încărcare care avansează foarte încet. Se oprește cu Ctrl+C.

Rulare (din C:\\dev\\IsaacLab):
    uv run --extra isaacsim python C:\\dev\\trace-humanoid\\isaac\\scripts\\demo_incarcare.py
  opțiuni: --task TRACE-G1-MultiMode  --minute 30 (cât durează până la 99%)
"""
import argparse
import random
import sys
import time

parser = argparse.ArgumentParser(description="Ecran de încărcare (demo, nu antrenează).")
parser.add_argument("--task", default="TRACE-G1-MultiMode")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--minute", type=float, default=30.0, help="cât durează bara până la 99%%")
args, _ = parser.parse_known_args()

W = 48
lines = [
    ("Task", args.task),
    ("Workflow", "manager-based"),
    ("RL library", "rsl_rl"),
    ("Physics", "isaacsim_physx"),
    ("Renderer", "n/a (no camera sensors)"),
    ("Visualizer", "none (headless)"),
    ("Device", "cuda:0"),
    ("Environments", str(args.num_envs)),
]
art = ["", "    \\   /", "  .-------.", "  | o   o |", "  |   _   |", "  '-------'", "", "Welcome to Isaac Lab 3!"]

print("╭─ Isaac Lab · train " + "─" * (W - 19) + "╮")
for i, (k, v) in enumerate(lines):
    print(f"│ {k:<13} {v:<{W - 16}} │      {art[i]}")
print("╰" + "─" * W + "╯")
print("\n\n")

total = args.minute * 60.0
t0 = time.time()
try:
    while True:
        frac = min(0.99, (time.time() - t0) / total)
        # avans neregulat, ca o încărcare reală
        p = int(frac * 100)
        filled = int(frac * 20)
        el = int(time.time() - t0)
        bar = "█" * filled + ("▌" if filled < 20 else "") + " " * (19 - filled)
        sys.stdout.write(f"\r  Launching simulation                           {bar} {p:3d}% [{el // 60:02d}:{el % 60:02d}]")
        sys.stdout.flush()
        time.sleep(random.uniform(0.5, 2.0))
except KeyboardInterrupt:
    print("\n[demo] oprit.")
