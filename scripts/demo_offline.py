"""Demo offline (fără Isaac): misiunea completă într-o clădire prăbușită 2.5D simplificată.

Robotul e simulat cinematic (în Isaac, locul lui îl ia politica RL). Toate celelalte
module sunt cele reale: hartă, traversabilitate, A* multi-mod, misiune, model termic,
baterie, localizare acustică. Rezultat: results/demo_mission.png + results/demo_log.txt

    python scripts/demo_offline.py [--seed 0] [--soc 0.35] [--ambient 35]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sar.config import MODES, Mode  # noqa: E402
from sar.mechatronics.battery import BatteryModel  # noqa: E402
from sar.mechatronics.motor_thermal import JointThermalModel, g1_leg_and_arm_motors  # noqa: E402
from sar.mission.state_machine import Detection, MissionConfig, MissionManager, MissionObs, State  # noqa: E402
from sar.navigation.elevation_map import ElevationMap  # noqa: E402
from sar.navigation.grid_navigation import GridNavigation  # noqa: E402
from sar.perception import acoustic  # noqa: E402

RES = 0.1
SX, SY = 24.0, 16.0
WALL = 2.6


# ------------------------------------------------------------------ lumea
def build_world(rng):
    nx, ny = int(SX / RES), int(SY / RES)
    g = np.zeros((nx, ny))
    c = np.full((nx, ny), np.inf)

    def box(x0, y0, x1, y1, h=WALL):
        g[int(x0 / RES):int(x1 / RES), int(y0 / RES):int(y1 / RES)] = h

    def beam(x0, y0, x1, y1, clr):
        c[int(x0 / RES):int(x1 / RES), int(y0 / RES):int(y1 / RES)] = clr

    # pereți exteriori, cu intrarea (ieșirea) în colțul stânga-jos
    box(0, 0, SX, 0.2); box(0, SY - 0.2, SX, SY); box(0, 0, 0.2, SY); box(SX - 0.2, 0, SX, SY)
    g[0:2, 6:25] = 0.0
    # pereți interiori -> 4 încăperi + hol
    box(8, 0, 8.2, 6); box(8, 8, 8.2, SY)          # perete vertical cu deschidere 6-8
    box(16, 0, 16.2, 9); box(16, 11, 16.2, SY)    # perete vertical cu deschidere 9-11
    box(8, 10, 16, 10.2)                           # perete orizontal; ușă 11-12.5
    g[int(11 / RES):int(12.5 / RES), int(10 / RES):int(10.2 / RES)] = 0.0
    # grindă căzută peste ușa din peretele orizontal -> ghemuit
    beam(10.5, 9.4, 13.0, 10.8, 1.15)
    # placă prăbușită în deschiderea din dreapta -> doar târâș
    beam(15.4, 8.8, 16.8, 11.2, 0.75)
    # moloz: blocuri netraversabile + rugozitate mică
    for _ in range(30):
        x, y = rng.uniform(1, SX - 1), rng.uniform(1, SY - 1)
        if x < 3 and 0.4 < y < 3:
            continue  # lăsăm intrarea liberă
        w, h = rng.uniform(0.3, 1.0, 2)
        box(x, y, min(x + w, SX - 0.2), min(y + h, SY - 0.2), rng.uniform(0.4, 1.0))
    g += np.where(g < 0.3, rng.uniform(0, 0.05, g.shape), 0)
    victims = [np.array([12.0, 14.0]), np.array([20.5, 13.5]), np.array([11.5, 2.5])]
    for v in victims:  # victima stă liberă (fără blocuri peste ea)
        i, j = (v / RES).astype(int)
        g[i - 4:i + 5, j - 4:j + 5] = np.minimum(g[i - 4:i + 5, j - 4:j + 5], 0.05)
    return g, c, victims


def line_of_sight(g, a, b):
    n = int(math.dist(a, b) / RES) + 1
    for k in range(1, n):
        p = a + (b - a) * k / n
        i, j = (p / RES).astype(int)
        if g[i, j] > 1.0:
            return False
    return True


def lidar_reveal(emap, g, c, pos, rmax=5.0):
    """Marchează ca observate celulele vizibile (raze 2D; pereții > 1 m opresc raza)."""
    for th in np.linspace(-math.pi, math.pi, 240, endpoint=False):
        d = np.array([math.cos(th), math.sin(th)])
        for r in np.arange(0.0, rmax, RES * 0.7):
            p = pos + d * r
            i, j = int(p[0] / RES), int(p[1] / RES)
            if not (0 <= i < g.shape[0] and 0 <= j < g.shape[1]):
                break
            emap.ground[i, j], emap.ceiling[i, j], emap.known[i, j] = g[i, j], c[i, j], True
            if g[i, j] > 1.0:
                break


# ------------------------------------------------------------------ cupluri sintetice
# cuplu static (Nm) pe grup [hip, knee/large, ankle, waist, arm] pentru fiecare mod
STATIC = {Mode.WALK: [12, 22, 10, 5, 2], Mode.CROUCH: [30, 60, 20, 10, 3],
          Mode.CRAWL: [15, 20, 6, 15, 14], "idle": [8, 14, 7, 4, 2]}


def joint_torques(mode, speed_frac, t, n_joints, group_idx):
    s = np.array(STATIC["idle" if speed_frac < 0.05 else mode], dtype=float)[group_idx]
    phase = 2 * math.pi * 1.8 * t + np.arange(n_joints) * 0.7
    tau = s * (1 + 0.6 * speed_frac * np.sin(phase))
    omega = 3.0 * speed_frac * np.cos(phase)
    return tau, omega


# ------------------------------------------------------------------ simulare
def run(seed=0, soc=0.35, ambient=35.0, t_max=1500.0, dt=0.1, verbose=True):
    rng = np.random.default_rng(seed)
    g, c, victims = build_world(rng)
    emap = ElevationMap(SX, SY, RES)
    nav = GridNavigation(emap, objective="time", plan_resolution=0.2)
    exit_xy = (1.0, 1.5)
    mm = MissionManager(nav, MissionConfig(exit_xy=exit_xy))

    motors = g1_leg_and_arm_motors()
    group_of = {"leg_hip": 0, "leg_large": 1, "ankle": 2, "waist": 3, "arm": 4}
    group_idx = np.array([group_of[m.name] for m in motors])
    thermal = JointThermalModel(motors, t_amb=ambient, substeps=1)
    battery = BatteryModel(soc=soc)

    x, y, yaw, t = 1.0, 1.5, 0.0, 0.0
    bearings, ac_est = [], []
    hist = {k: [] for k in ("t", "x", "y", "mode", "state", "soc", "tw", "power")}
    wall_t0 = time.time()
    while t < t_max and mm.state != State.DONE:
        pos = np.array([x, y])
        if round(t / dt) % 10 == 0:  # 1 Hz: hartă + traversabilitate + estimarea întoarcerii
            lidar_reveal(emap, g, c, pos)
            nav.refresh()
            if round(t / dt) % 100 == 0:
                mm.update_return_estimate(MissionObs(t, x, y, yaw))

        dets = []
        for v in victims:  # cameră termică: FOV +-60°, 6 m, linie de vedere
            d = math.dist(pos, v)
            ang = math.atan2(v[1] - y, v[0] - x) - yaw
            ang = math.atan2(math.sin(ang), math.cos(ang))
            if d < 6.0 and abs(ang) < math.radians(60) and line_of_sight(g, pos, v):
                conf = float(np.clip(0.95 - 0.06 * d + rng.normal(0, 0.05), 0, 1))
                dets.append(Detection(v + rng.normal(0, 0.15, 2), conf, "thermal"))

        if round(t / dt) % 40 == 0:  # la 4 s: ascultă (cea mai apropiată victimă strigă)
            unfound = [v for v in victims if not any(np.linalg.norm(v - cf) < 1.5 for cf in mm.confirmed)]
            if unfound:
                v = min(unfound, key=lambda v: math.dist(pos, v))
                if math.dist(pos, v) < 14.0:
                    sig = acoustic.simulate_array([*v, 0.2], [x, y, 1.2], yaw, kind="voice",
                                                  snr_db=12, rubble_atten_db=6, rng=rng)
                    if not bearings or math.dist(bearings[-1][0], pos) > 1.0:
                        bearings.append((pos.copy(), acoustic.bearing_world(sig, 48000, yaw)))
                    bearings = bearings[-3:]
                    est, res = acoustic.triangulate(bearings)
                    if est is not None and res < 0.5 and 0 < est[0] < SX and 0 < est[1] < SY:
                        ac_est.append(est)
                        dets.append(Detection(est, 0.5, "acoustic"))

        tilt_fall = False  # în Isaac: din IMU (înclinare > 60°) sau înălțimea bazinului
        obs = MissionObs(t, x, y, yaw, fallen=tilt_fall, battery_wh=battery.energy_left_wh,
                         max_winding_temp=float(thermal.t_w.max()), detections=dets)
        cmd = mm.update(obs)

        # "robotul": în Isaac aici rulează politica RL care urmărește (vx, wz, înălțime)
        derate = float(thermal.derate_factor().min())
        vx = cmd.vx * max(derate, 0.3)
        yaw += cmd.wz * dt
        nx_, ny_ = x + vx * math.cos(yaw) * dt, y + vx * math.sin(yaw) * dt
        i, j = int(nx_ / RES), int(ny_ / RES)
        if g[i, j] < 0.3 and c[i, j] - g[i, j] >= MODES[cmd.mode].min_clearance - 0.05:
            x, y = nx_, ny_

        tau, omega = joint_torques(cmd.mode, vx / MODES[Mode.WALK].max_speed, t, len(motors), group_idx)
        thermal.step(tau, dt)
        p = battery.electrical_power(tau, omega, thermal.p_cu)
        battery.step(p, dt)

        for k, val in (("t", t), ("x", x), ("y", y), ("mode", int(cmd.mode)), ("state", mm.state.name),
                       ("soc", battery.soc), ("tw", float(thermal.t_w.max())), ("power", p)):
            hist[k].append(val)
        t += dt

    log = [f"[{tt:7.1f}s] {msg}" for tt, msg in mm.log]
    summary = (f"victime: {len(mm.confirmed)}/{len(victims)} confirmate | timp misiune {t:.0f} s | "
               f"energie {battery.energy_used_wh:.1f} Wh | T bobinaj max {max(hist['tw']):.1f} °C | "
               f"stare finală {mm.state.name} | timp de calcul {time.time() - wall_t0:.0f} s")
    if verbose:
        print("\n".join(log))
        print(summary)
    return dict(g=g, c=c, victims=victims, emap=emap, nav=nav, mm=mm, hist=hist, ac_est=ac_est,
                log=log, summary=summary, exit_xy=exit_xy)


def plot(r, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    h = r["hist"]
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.55, 1], hspace=0.45, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    # harta "adevărată": mod cerut în fiecare celulă
    from sar.navigation.traversability import classify
    true_modes = classify(r["g"], np.minimum(r["c"], r["g"] + 10) - r["g"], np.ones_like(r["g"], bool), RES)
    cmap = ListedColormap(["#eef1f4", "#f6c177", "#e0607e", "#3b4252"])
    ax.imshow(true_modes.T, origin="lower", extent=(0, SX, 0, SY), cmap=cmap, vmin=-0.5, vmax=3.5)
    unknown = ~r["emap"].known
    ax.imshow(np.where(unknown.T, 1.0, np.nan), origin="lower", extent=(0, SX, 0, SY),
              cmap=ListedColormap(["#9aa3ad"]), alpha=0.55)
    from matplotlib.lines import Line2D
    xs, ys, ms = np.array(h["x"]), np.array(h["y"]), np.array(h["mode"])
    colors = {0: "#2b6cb0", 1: "#dd6b20", 2: "#c53030"}
    handles = []
    for m, col in colors.items():
        sel = ms == m
        ax.scatter(xs[sel], ys[sel], s=2, c=col)
        handles.append(Line2D([], [], color=col, lw=3, label=f"traseu: {MODES[Mode(m)].name}"))
    for v in r["victims"]:
        ax.plot(*v, "kx", ms=11, mew=2.5)
    for cf in r["mm"].confirmed:
        ax.add_patch(plt.Circle(cf, 0.6, fill=False, ec="#2f855a", lw=2.5))
    if r["ac_est"]:
        a = np.array(r["ac_est"])
        ax.scatter(a[:, 0], a[:, 1], s=14, marker="^", c="#6b46c1", alpha=0.6)
    ax.plot(*r["exit_xy"], "s", c="#2f855a", ms=10)
    handles += [
        Line2D([], [], ls="", marker="^", c="#6b46c1", ms=7, label="estimări acustice"),
        Line2D([], [], ls="", marker="s", c="#2f855a", ms=8, label="intrare / ieșire"),
        Line2D([], [], ls="", marker="x", c="k", ms=8, mew=2, label="victimă (adevăr)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="#2f855a", mew=2, ms=9, label="victimă confirmată"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=8)
    ax.set_title("Misiune SAR: hartă (alb=mers, galben=ghemuit, roz=târâre, gri=neexplorat)", fontsize=10)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    t = np.array(h["t"])
    states = [s.name for s in State]
    panels = [
        ([states.index(s) for s in h["state"]], "stare", dict(yticks=range(len(states)), yticklabels=states)),
        (ms, "mod locomoție", dict(yticks=[0, 1, 2], yticklabels=["mers", "ghemuit", "târâre"])),
        (np.array(h["soc"]) * 100, "baterie [%]", {}),
        (h["tw"], "T bobinaj max [°C]", {}),
    ]
    for k, (val, lab, kw) in enumerate(panels):
        a = fig.add_subplot(gs[k, 1])
        a.plot(t, val, lw=1.2, c="#2b6cb0")
        a.set_ylabel(lab, fontsize=9)
        a.set(**kw)
        a.tick_params(labelsize=7)
        a.grid(alpha=0.3)
        if k == 3:
            a.axhline(95, ls="--", c="#c53030", lw=1, label="prag pauză")
            a.legend(fontsize=7)
            a.set_xlabel("timp [s]")
    fig.suptitle(r["summary"], fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"salvat: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--soc", type=float, default=0.35)
    ap.add_argument("--ambient", type=float, default=35.0)
    args = ap.parse_args()
    res = run(args.seed, args.soc, args.ambient)
    root = Path(__file__).resolve().parents[1] / "results"
    plot(res, root / "demo_mission.png")
    (root / "demo_log.txt").write_text("\n".join(res["log"] + [res["summary"]]), encoding="utf-8")
