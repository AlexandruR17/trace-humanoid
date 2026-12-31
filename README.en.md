<div align="center">

# TRACE · Humanoid Search & Rescue on NVIDIA Isaac

### Autonomous post-earthquake search-and-rescue humanoid on NVIDIA Isaac

**T**hermal-acoustic **R**escue **A**utonomous **C**rawling **E**xplorer

[![NVIDIA Isaac Sim](https://img.shields.io/badge/NVIDIA-Isaac%20Sim%206.2-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/isaac/sim)
[![NVIDIA Isaac Lab](https://img.shields.io/badge/NVIDIA-Isaac%20Lab%203.0-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://isaac-sim.github.io/IsaacLab/)
[![PhysX](https://img.shields.io/badge/NVIDIA-PhysX%205-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/physx-sdk)
<br>
[![Unitree G1](https://img.shields.io/badge/Robot-Unitree%20G1-1f1f1f?style=for-the-badge)](https://www.unitree.com/g1)
[![RSL-RL PPO](https://img.shields.io/badge/RL-RSL--RL%20PPO-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://github.com/leggedrobotics/rsl_rl)
[![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![GPU](https://img.shields.io/badge/GPU-RTX%205080-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#hardware-and-software)

*Project for the **Advanced Mechatronic Systems** course · 2026–2027*

**[🇷🇴 Versiunea în română](README.md)**

<img src="results/media/hero_misiune.jpg" width="85%" alt="Unitree G1 crouching under the collapsed slab of the building">

*The Unitree G1 crouches under the collapsed slab of a 5-storey apartment block (NVIDIA Isaac Sim, RTX rendering).*

</div>

---

## Contents

1. [What the robot does](#what-the-robot-does)
2. [The four locomotion modes](#the-four-locomotion-modes)
3. [System architecture](#system-architecture)
4. [The scene: a collapsed block in a Bucharest district](#the-scene-a-collapsed-block-in-a-bucharest-district)
5. [RL training, with photo and video evidence](#rl-training-with-photo-and-video-evidence)
6. [Full mission tests](#full-mission-tests)
7. [The offline part: mechatronics, perception, navigation](#the-offline-part-mechatronics-perception-navigation)
8. [Hardware and software](#hardware-and-software)
9. [Project structure](#project-structure)
10. [Running](#running)
11. [Status and plan](#status-and-plan)

---

## What the robot does

After an earthquake, the voids inside a collapsed building are too low and too unstable for rescuers.
TRACE sends in a humanoid robot that:

- **enters the building** and picks its own locomotion mode from the free space above it;
- **gets up on its own** after a fall: upright if there is room, on all fours if it is under a slab;
- **finds survivors** with a simulated thermal camera and a microphone array;
- **watches its motors and battery** (electro-thermal model, energy balance) and returns in time.

Everything runs in **NVIDIA Isaac Sim / Isaac Lab**, with the **Unitree G1** robot (37 joints) physically
simulated in PhysX. Every joint has the real torque limits of its motor. Walking, crouched walking
and getting up after a fall are **neural-network policies trained with reinforcement learning** (PPO), with
4096 simulated robots in parallel on the GPU. Walking on all fours uses **computed trajectories**: inverse
kinematics and optimization in MuJoCo, with no training.

<div align="center">

| 🧠 Trained RL policies | ⏱️ Total training time | 🤖 Simulation steps | 🧪 Mission tests |
|:---:|:---:|:---:|:---:|
| **3** (13 versions) | **~14 h 20 min** on GPU | **~2.56 billion** | **11** (M1–M11), all documented |

</div>

---

## The four locomotion modes

The robot picks its mode from the free space, computed from the scene geometry: the lowest slab above it
and up to 1.6 m ahead.

| | Mode | When | Control | Evidence |
|:---:|---|---|---|:---:|
| **1** | **Walk** | free space ≥ 1.45 m | MultiMode | <img src="results/media/misiune_m4_trecere.gif" width="260"> |
| **2** | **Crouch** | 1.0 – 1.45 m | MultiMode (pelvis lowered to fit the ceiling) | <img src="results/media/misiune_m1_intrare.gif" width="260"> |
| **3** | **All fours** | < 1.0 m | computed trajectories; Crawl for recovery | <img src="results/media/crawl_v2.gif" width="260"> |
| **4** | **Recovery after a fall** | depends on space: upright if there is room, otherwise on all fours | StandUp / Crawl | <img src="results/media/standup_v2.gif" width="260"> |

```mermaid
stateDiagram-v2
    direction LR
    [*] --> WALK
    WALK --> CROUCH: free < 1.45 m
    CROUCH --> WALK: free ≥ 1.50 m
    WALK --> ALL_FOURS: free < 1.0 m (stop 1 s)
    CROUCH --> ALL_FOURS: free < 1.0 m (stop 1 s)
    WALK --> RECOVER: fall, room to stand
    CROUCH --> RECOVER: fall, room to stand
    CROUCH --> ALL_FOURS: fall under a slab
    ALL_FOURS --> RECOVER: open sky 2 s / tipped over with room
    RECOVER --> WALK: standing 1 s
    RECOVER --> ALL_FOURS: low ceiling
    WALK --> FOUND: victim within 1.3 m
    ALL_FOURS --> FOUND: victim within 1.3 m
    FOUND --> [*]
```

---

## System architecture

```mermaid
flowchart LR
    subgraph SIM["NVIDIA Isaac Sim 6.2 · PhysX 5 · RTX"]
        G1["Unitree G1<br/>37 joints<br/>real torques"]
        SCENE["Collapsed block<br/>+ Bucharest district"]
        SENS["Sensors<br/>IMU · ground scanner · ceiling scanner<br/>contacts"]
    end
    subgraph POL["RL policies (PyTorch, exported .pt / .onnx)"]
        MM["MultiMode<br/>walk + crouch"]
        SU["StandUp<br/>get up"]
        CR["Crawl<br/>recovery on all fours"]
    end
    QG["Computed trajectories<br/>descent · all fours · rise"]
    subgraph BRAIN["TRACE mission"]
        FSM["State machine<br/>4 modes"]
        CLR["Free space<br/>from geometry"]
        NAV["Navigation<br/>2.5D map · multi-mode A*"]
        PER["Perception<br/>thermal camera · acoustics"]
        MEC["Mechatronics<br/>motor thermal · battery"]
    end
    SENS --> MM & SU & CR
    SCENE --> CLR --> FSM
    FSM -->|selects mode| MM & SU & CR & QG
    MM & SU & CR & QG -->|joint targets 50 Hz| G1
    NAV -.-> FSM
    PER -.-> FSM
    MEC -.-> FSM
```

Dotted lines are modules that already exist and are tested offline, and that will be connected to the
Isaac mission next (see [Status and plan](#status-and-plan)).

---

## The scene: a collapsed block in a Bucharest district

<div align="center">
<img src="results/media/misiune_sub_placa.jpg" width="85%" alt="The robot under the collapsed slab, with its lamp on">

*Four moments from the first test: entering under the slab, then moving forward in the dark with the robot's lamp.*
</div>

**The district** (`isaac/trace_isaac/tasks/mission/city.py`) is generated procedurally:

- 5- and 11-storey apartment blocks with balconies (many glazed), air-conditioning units, stairwell entrances
  and lift rooms;
- a tower block, a 2 × 2-lane boulevard, a side street, parked cars, trees and street lamps;
- at the incident site, a fire truck and an ambulance.

**The incident site** (`site.py`) is a section of a 5-storey block that collapsed "pancake" style, with 70
large rubble pieces around it and 80 small pieces scattered around, some on the route:

| x from start | Zone | Free space | Mode |
|---|---|---|---|
| 0 – 5.5 m | courtyard, rubble | open sky | 1. walk |
| 5.5 – 11.5 m | entrance and the void under the first-floor slab | 1.15 m | 2. crouch |
| ~11 m | before the low gap | 0.75 m ahead | stop 1 s, then 3. all fours |
| 11.5 – 16.5 m | crack, then a very tight gap | 0.75 m | 3. all fours |
| 16.5 – 24.5 m | the ground-floor room that stayed intact | 2.3 m | 4. get up, then 1. walk |

The victim (a capsule for now) is 21.5 m from the start, in the room.

**The simulation camera** follows the robot from behind, from the side or from above. It lowers itself under
slabs, can show the building in cross-section and has a lamp (keys `C`, `1`, `2`, `3`, `V`, `L`).

---

## RL training, with photo and video evidence

All policies are trained with **PPO (RSL-RL)** in Isaac Lab, on **4096 robots in parallel**, with an MLP
[512, 256, 128] (ELU) for both actor and critic, at 50 Hz. Each version starts from the previous one
(fine-tuning). The full log, with configurations, value tables and observations, is in
**[docs/antrenamente.md](docs/antrenamente.md)** (in Romanian).

| # | Policy | Version | What changed | Iterations | Time | Result |
|---|---|---|---|---:|---:|---|
| A1 | MultiMode | v1 | walking + crouching under low ceilings, height command | 3000 | 1 h 15 min | height error 4.7 cm |
| A2 | StandUp | v1 | getting up from belly, back, side | 3000 | 1 h 10 min | ~95% of the time upright, but jumping |
| A3 | StandUp | v2 | real torques, no jumping | +1500 | 35 min | rises via knees and hands, ~2 s |
| A4 | Crawl | v1 | crawling under 0.65 m | 3000 | 1 h 25 min | slides on its belly (reward hacking) |
| A5 | Crawl | v2 | body lifted, belly contact penalized | 3000 | 1 h 43 min | **walks on all fours** |
| A6 | Crawl | v3 | also starts from standing | +1500 | 47 min | gets down on all fours in ~1.5 s |
| A7 | MultiMode | v2 | robot with real torques | +1500 | 65 min | height error 2.5 cm |
| A8 | Crawl | v4 | rubble on the ground + starting from a walk | +1500 | 48 min | 81% of max velocity reward on rubble |
| A9 | MultiMode | v3 | crouched walking on the feet, not the knees | +1500 | 68 min | knees on the ground ~0.2% of the time, arms −23% |
| A10 | Crawl | v5 | all fours with shoulders and head up | +2000 | 86 min | shoulders up 94% of the time, speed 55% of max |
| A11 | StandUp | v3 | slow rise (max 0.4 m/s) | +1500 | 45 min | just as reliable (~93% standing), calmer motion |
| A12 | Crawl | v6 | getting down by kneeling | +1500 | ~68 min | no longer falls backwards, but often stands still |
| A13 | Crawl | v7 | knees down | +1500 | 66 min | good posture, but stays in place in the mission (M8) |

From v5 on, the posture rewards made standing still pay more than walking. Instead of one more training run, walking on
all fours was replaced with computed trajectories (A15 in the log). MuJoCo check: 35 of 40 complete passes under the
0.75 m slab and 80 of 80 rises.

### Learning progress

<div align="center">
<img src="results/media/chart_multimode_v1.png" width="90%" alt="MultiMode v1 learning curve">
<br><br>
<img src="results/media/chart_versions.png" width="90%" alt="Version comparison">
</div>

### Getting up after a fall (StandUp)

| v1: 300 N·m torques | v2: the G1's real torques |
|:---:|:---:|
| <img src="results/media/standup_v1.gif" width="400"> | <img src="results/media/standup_v2.gif" width="400"> |
| crouches and jumps up explosively | leans on knees and hands, then rises without a flight phase |

<div align="center">
<img src="results/standup_v2_secventa.jpg" width="85%" alt="StandUp v2 sequence">

*StandUp v2: the full sequence of getting up from the ground.*
</div>

### From belly sliding to walking on all fours (Crawl)

| v1: belly sliding | v2: "bear crawl" | v3: from standing to all fours |
|:---:|:---:|:---:|
| <img src="results/media/crawl_v1.gif" width="270"> | <img src="results/media/crawl_v2.gif" width="270"> | <img src="results/media/crawl_v3_din_picioare.gif" width="270"> |
| the policy found a shortcut: pushes with its arms, one leg in the air | belly penalized, lifted torso rewarded: palms and toes on the ground | 30% of episodes start standing; it gets down without falling backwards |

<div align="center">
<img src="results/crawl_v2_postura.jpg" width="60%" alt="Crawl v2 posture">

*Crawl v2: the "bear crawl" posture, with the pelvis high and support on palms and toes.*
</div>

---

## Full mission tests

Every mission test exposed a problem, and every problem got a documented fix. The tests use the real
policies in the full scene.

| Test | What happened | Cause | Fix |
|---|---|---|---|
| **M1** | stays crouched ~30 s under the slab, then falls backwards when switching to crawl | MultiMode trained on another robot (300 N·m); Crawl had never started from standing | MultiMode v2 (real torques), Crawl v3 (standing starts), pause before crawling |
| **M2** | under the 1.15 m slab it moves forward on its knees, arms raised | easier for the real motors than a deep crouch | MultiMode v3 (knees on the ground penalized) |
| **M3** | switches wrongly between crawling and getting up at the entrance | the ceiling scanner is mounted on the torso and no longer looks up on all fours | free space computed from the scene geometry |
| **M4** | ends up sitting after switching to crawl | a posture never seen in training | tip-over detection + recovery based on space |
| **M5** | trips over a stone when switching to crawl mid-walk | Crawl trained only on a flat floor, from rest | stop before crawling + Crawl v4 (rubble, starting from a walk) |
| **M6** | reaches the victim, but keeps its head near the ground on all fours and gets up abruptly | the reward only asked for a high waist; the rise was too fast | Crawl v5, StandUp v3 |
| **M7** | falls backwards while getting down on all fours | starts the descent while still walking | waits until stopped + Crawl v6 |
| **M8** | gets down well, then stays still | the rewards paid for standing still | computed descent and all-fours gait |
| **M9** | falls next to the 0.75 m slab | probably started with one foot ahead | waits for parallel feet, re-optimized descent |
| **M10** | passes under the slab on all fours, but gets up strangely | StandUp is trained for falls, not for all fours | computed rise |
| **M11** | appears to work, including the rise | – | to be confirmed with a recorded run |

| M1: entering the building | M3: getting on all fours at the entrance | M4: the analysed fall |
|:---:|:---:|:---:|
| <img src="results/media/misiune_m1_intrare.gif" width="270"> | <img src="results/media/misiune_m3_patru_labe.gif" width="270"> | <img src="results/misiune_test4_rasturnat.jpg" width="270"> |

The mission script prints one line per second and writes a CSV log, which was used to analyse the falls:

```
[TRACE]   t= 10.12 MERS     x=  5.33 h=0.75 vertical=1.00 piept_jos= 0.02 liber=1.41 v=0.56 cmd=(0.35, 0.05)
[TRACE] t= 10.22 s  MERS -> TARARE  (spațiu liber 1.15 m)
[TRACE]   t= 11.14 TARARE   x=  6.07 h=0.19 vertical=0.53 piept_jos=-0.91 liber=1.15 v=1.25 cmd=(0.10, 0.00)
[TRACE] t= 13.70 s  TARARE -> RIDICARE  (răsturnat (piept_jos=-0.78), mă ridic și reiau)
```

*Excerpt from test M5 (log in Romanian): the robot switches to crawling at 0.56 m/s, trips, and within 1 s
is on its back (`piept_jos` = "chest down" = −0.91). Tip-over detection starts the recovery.*

---

## The offline part: mechatronics, perception, navigation

The modules in `sar/` are pure Python with unit tests and run without Isaac. The offline demo runs the full
mission in a 2.5D world: exploration, detection, confirmation, return and thermal pauses.

<div align="center">
<img src="results/demo_mission.png" width="85%" alt="Offline demo: the full mission">
</div>

| Module | What it does |
|---|---|
| `mechatronics/motor_thermal.py` | electro-thermal motor model (2 nodes: winding and housing) with torque derating when overheating |
| `mechatronics/battery.py` | energy balance and battery state of charge |
| `perception/thermal_camera.py` | thermal camera simulated from segmentation and depth, with a classic detector |
| `perception/acoustic.py` | GCC-PHAT, direction of arrival (DOA), triangulation |
| `navigation/elevation_map.py` | 2.5D map with floor and ceiling |
| `navigation/traversability.py` | which locomotion mode each cell requires |
| `navigation/planner.py` | A* over (cell, mode) and path following (pure pursuit) |
| `mission/state_machine.py` | mission manager: explore, investigate, confirm, return, safety |

| Component | Offline demo | Isaac Sim |
|---|---|---|
| Map, traversability, A*, mission | the real modules | the same modules |
| Acoustic localization | the real module (simulated signals) | the same module, positions from Isaac |
| Thermal model, battery | the real modules | the same, with the real torques from physics |
| Robot motion | kinematic (a point on the map) | RL policy on the G1 |
| Thermal detection | geometric (distance, field of view) | simulated thermal camera + YOLO |

---

## Hardware and software

| | |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5080 (laptop) |
| **Simulator** | NVIDIA Isaac Sim 6.2, PhysX 5 (GPU), RTX rendering |
| **RL framework** | NVIDIA Isaac Lab 3.0, RSL-RL (PPO) |
| **Robot** | Unitree G1, 37 joints, real torque limits (88–139 N·m in the legs, 25 N·m in the arms) |
| **System** | Windows 11, Python, PyTorch (CUDA) |
| **Speed** | 37,000 – 79,000 simulation steps per second, depending on the scene |

Installing Isaac Lab on Windows is described step by step in [INSTALARE.md](INSTALARE.md) (in Romanian).

---

## Project structure

```
sar/                        # system modules (pure Python, tested, no Isaac)
  config.py                 # robot and locomotion-mode parameters
  mechatronics/             # motor thermal model, battery
  perception/               # simulated thermal camera, acoustic localization
  navigation/               # 2.5D map, traversability, multi-mode A*
  mission/                  # mission manager
scripts/
  demo_offline.py           # the full mission in a 2.5D world (no Isaac)
  grafice_antrenamente.py   # the README charts, from the values in docs/antrenamente.md
tests/                      # unit tests (pytest)
isaac/                      # the trace_isaac Isaac Lab package, see isaac/README.md
  trace_isaac/robots.py     # G1 with real torque limits
  trace_isaac/quad_gait.py  # all fours: computed descent, gait and rise
  trace_isaac/tasks/
    multimode/              # TRACE-G1-MultiMode: walk + crouch, terrain with low ceilings
    standup/                # TRACE-G1-StandUp: getting up after a fall
    crawl/                  # TRACE-G1-Crawl: all fours, terrain with rubble
    mission/                # TRACE-G1-Mission: the district, the collapsed block, the camera
  scripts/trace_mission.py  # the Isaac mission: the 4-mode state machine
  scripts/check_task.py     # checks a task (prints the full error)
docs/antrenamente.md        # log of training runs and mission tests
results/                    # charts, images and animations from the simulation
```

---

## Running

### The offline part (no Isaac)

```bat
pip install numpy matplotlib pytest
python -m pytest -q
python scripts\demo_offline.py
```

Options: `--seed 3` (another building), `--soc 0.15` (low battery: tests the return),
`--ambient 45` (hot environment: tests the thermal pause).

### The mission in Isaac Sim

```bat
cd C:\dev\IsaacLab
uv pip install -e C:\dev\trace-humanoid\isaac
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\trace_mission.py --viz kit physics=isaacsim_physx
```

### Training

```bat
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TRACE-G1-Crawl physics=isaacsim_physx
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TRACE-G1-Crawl --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```

All tasks and options are described in [isaac/README.md](isaac/README.md) (in Romanian).

---

## Status and plan

### Done ✅

- the offline modules (mechatronics, perception, navigation, mission), with tests and a demo;
- the MultiMode v3, StandUp v3 and Crawl v7 policies, all on the G1 with real torques;
- getting down, walking and rising on all fours, on computed trajectories;
- the Bucharest district and the collapsed block;
- the Isaac mission with the 4 modes, space-aware recovery, the camera and the diagnostic log.

### In progress 🔧

- **the full mission test**, from the street to the victim, without falls.

### Next 📋

1. the mission end to end, recorded (video + CSV log);
2. the motor thermal model and the battery, driven by the real torques from Isaac;
3. the thermal camera in Isaac (Replicator), synthetic data and a thermal/RGB YOLO detector;
4. acoustic localization with positions from Isaac;
5. the traversability network and the A* planner instead of the fixed route;
6. sim-to-sim: the exported policies (ONNX) running in another physics simulator;
7. experiments, the final video and the report.

| Week | Deliverable | Status |
|---|---|---|
| 1 (Dec 1–7) | Installation, G1 walking on flat/rough terrain, own Isaac Lab project | ✅ done |
| 2 (Dec 8–14) | Multi-mode policy; crawl and stand-up policies; map and mission in Isaac | 🔧 almost done |
| 3 (Dec 15–21) | Actuator, thermal and battery model in Isaac | 📋 next |
| 4 (Dec 22–28) | Synthetic data (Replicator), thermal camera in Isaac | 📋 next |
| 5 (Dec 29–Jan 4) | Thermal/RGB YOLO, traversability network, planner in the mission | 📋 next |
| 6 (Jan 5–10) | Sim-to-sim (PhysX ↔ Newton/MuJoCo-Warp), experiments, video, report | 📋 next |

---

<div align="center">

*Built with NVIDIA Isaac Sim and Isaac Lab. NVIDIA, Isaac Sim, Isaac Lab and PhysX are trademarks of NVIDIA
Corporation. Unitree and G1 are trademarks of Unitree Robotics. Academic project, not officially affiliated
with these companies.*

</div>
