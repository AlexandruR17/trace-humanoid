"""DEMO: ecran de încărcare care imită pornirea unui antrenament Isaac Lab. NU antrenează nimic.

Nu pornește Isaac Sim, nu folosește placa video și nu scrie nimic pe disc. Afișează antetul, un jurnal
inventat în stilul celui NVIDIA Omniverse / Isaac Sim care umple consola și o bară de încărcare care avansează
foarte încet. Se oprește cu Ctrl+C.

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
print("NVIDIA Omniverse Kit  |  Isaac Sim 5.1  |  (c) NVIDIA Corporation")
print("Starting kit application with the following args: --no-window --/app/fastShutdown=1 --enable omni.physx")
print()

EXTS = [
    "omni.kit.async_engine", "omni.client", "omni.usd.libs", "omni.kit.loop-isaac", "omni.kit.renderer.core",
    "omni.gpu_foundation", "omni.hydra.rtx", "omni.kit.window.viewport", "omni.usd", "omni.kit.commands",
    "omni.physx.foundation", "omni.physx", "omni.physx.tensors", "omni.physx.fabric", "omni.usdphysics",
    "isaacsim.core.api", "isaacsim.core.utils", "isaacsim.core.prims", "isaacsim.core.cloner",
    "isaacsim.sensors.physx", "isaacsim.robot.schema", "isaacsim.storage.native", "omni.replicator.core",
    "omni.syntheticdata", "omni.warp.core", "omni.kit.viewport.utility", "omni.kit.material.library",
    "omni.kit.manipulator.prim", "omni.fabric.commands", "usdrt.scenegraph", "omni.graph.core", "omni.graph.action",
    "omni.kit.widget.stage", "omni.kit.primitive.mesh", "omni.kit.stage_templates", "omni.isaac.ml_archive",
    "isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl", "isaaclab_physx",
]
WARN = [
    "[Warning] [usdrt.population.plugin] Last global time was not created. Did you call setEnableUsdNoticeHandling?",
    "[Warning] [omni.kit.app.plugin] No crash reporter present, dumps uploading isn't available.",
    "[Warning] [omni.physx.plugin] PhysX warning: GPU dynamics enabled, broadphase type set to GPU.",
    "[Warning] [carb.windowing-glfw.plugin] GLFW initialization failed (headless mode).",
    "[Warning] [omni.fabric.plugin] Fabric population: attribute primvars:displayColor skipped.",
]
INFO = [
    "[Info] [carb] Logging to file: C:/Users/user/.nvidia-omniverse/logs/Kit/Isaac-Sim/5.1/kit.log",
    "[Info] [omni.gpu_foundation_factory.plugin] Device 0: NVIDIA GeForce RTX, driver 581.xx, CUDA 13.0",
    "[Info] [omni.gpu_foundation_factory.plugin] GPU memory: 8188 MB, Vulkan 1.4",
    "[Info] [omni.hydra.rtx.plugin] RTX renderer disabled (headless)",
    "[Info] [omni.physx.plugin] PhysX SDK 5.6 initialized, CUDA context created",
    "[Info] [omni.usd] Stage opened: anon:World",
    "[Info] [isaaclab.terrains] Generating terrain: 60 sub-terrains (8.0 x 8.0 m)",
    "[Info] [isaaclab.scene] Cloning environments: 4096",
]


def stamp() -> str:
    el = time.time() - t0
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + f" [{int(el * 1000):,}ms]"


def kit_line() -> str:
    r = random.random()
    if r < 0.08:
        return f"{stamp()} {random.choice(WARN)}"
    if r < 0.20:
        return f"{stamp()} {random.choice(INFO)}"
    ext = random.choice(EXTS)
    ver = f"{random.randint(0, 3)}.{random.randint(0, 40)}.{random.randint(0, 9)}"
    return f"[{time.time() - t0:.3f}s] [ext: {ext}-{ver}] " + random.choice(["startup", "startup", "ready"])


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
        # jurnalul NVIDIA Omniverse / Isaac Sim curge deasupra barei, ca la o pornire reală
        for _ in range(random.choice([1, 1, 2, 3, 8])):
            sys.stdout.write("\r" + " " * 100 + "\r" + kit_line() + "\n")
        sys.stdout.write(f"  Launching simulation                           {bar} {p:3d}% [{el // 60:02d}:{el % 60:02d}]")
        sys.stdout.flush()
        time.sleep(random.uniform(0.05, 0.6))
except KeyboardInterrupt:
    print("\n[demo] oprit.")
