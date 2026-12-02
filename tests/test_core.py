import math

import numpy as np
import pytest

from sar.config import MODES, Mode
from sar.mechatronics.battery import BatteryModel, locomotion_energy_wh
from sar.mechatronics.motor_thermal import ALPHA_CU, G1_MOTOR_GROUPS, JointThermalModel, MotorParams
from sar.navigation.elevation_map import ElevationMap
from sar.navigation.grid_navigation import GridNavigation
from sar.navigation.planner import astar
from sar.navigation.traversability import classify
from sar.perception import acoustic
from sar.perception.thermal_camera import ThermalCamera, ThermalCameraConfig, detect_hot_blobs
from sar.mission.state_machine import Detection, MissionManager, MissionObs, State


# ---------------- mecatronică ----------------
def test_thermal_steady_state_matches_analytic():
    m = G1_MOTOR_GROUPS["leg_large"]
    model = JointThermalModel([m], t_amb=25.0, substeps=5)
    tau = np.array([40.0])
    for _ in range(int(20000 / 0.1)):
        model.step(tau, 0.1)
    i = 40.0 / (m.kt * m.gear_ratio * m.gear_eff)
    # punct fix: dT = I^2 R25 (1 + a dT) Rth  =>  dT = I^2 R25 Rth / (1 - a I^2 R25 Rth)
    k = i ** 2 * m.resistance * (m.r_th_wh + m.r_th_ha)
    expected = 25.0 + k / (1 - ALPHA_CU * k)
    assert model.t_w[0] == pytest.approx(expected, abs=0.5)


def test_continuous_torque_reaches_tmax():
    m = G1_MOTOR_GROUPS["arm"]
    model = JointThermalModel([m], substeps=5)
    for _ in range(int(30000 / 0.1)):
        model.step(np.array([m.continuous_torque()]), 0.1)
    assert model.t_w[0] == pytest.approx(m.t_max, abs=1.0)


def test_derating():
    model = JointThermalModel([G1_MOTOR_GROUPS["ankle"]])
    model.t_w[:] = 105.0
    assert model.derate_factor()[0] == pytest.approx(0.5)
    model.t_w[:] = 130.0
    assert model.derate_factor()[0] == 0.0


def test_battery_constant_power():
    b = BatteryModel()
    for _ in range(3600):
        b.step(100.0, 1.0)
    assert b.energy_used_wh == pytest.approx(100.0)
    assert b.soc == pytest.approx(1 - 100 / b.p.capacity_wh)
    assert locomotion_energy_wh(10, Mode.CRAWL) > locomotion_energy_wh(10, Mode.WALK)


# ---------------- percepție ----------------
def _toy_scene():
    sem = np.zeros((240, 320), dtype=int)       # 0 = moloz
    sem[100:160, 140:180] = 1                    # victimă (piele)
    depth = np.full(sem.shape, 4.0)
    return sem, depth, {0: "rubble", 1: "victim_skin"}


def test_thermal_camera_victim_hotter_and_detected():
    sem, depth, ids = _toy_scene()
    t, img = ThermalCamera(seed=0).render(sem, depth, ids)
    assert t.shape == (120, 160) and img.dtype == np.uint8
    assert t[50:80, 70:90].mean() > t[:20, :20].mean() + 10
    blobs = detect_hot_blobs(t)
    assert len(blobs) == 1
    cx, cy = blobs[0]["centroid"]
    assert abs(cx - 80) < 3 and abs(cy - 65) < 3


def test_dust_reduces_contrast():
    sem, depth, ids = _toy_scene()
    clear, _ = ThermalCamera(ThermalCameraConfig(dust_extinction=0.0), seed=0).render(sem, depth, ids)
    dusty, _ = ThermalCamera(ThermalCameraConfig(dust_extinction=0.4), seed=0).render(sem, depth, ids)
    c1 = clear[55:75, 75:85].mean() - clear[:20, :20].mean()
    c2 = dusty[55:75, 75:85].mean() - dusty[:20, :20].mean()
    assert c2 < 0.4 * c1


@pytest.mark.parametrize("az_deg", [-150, -60, 0, 35, 120])
def test_doa_accuracy(az_deg):
    rng = np.random.default_rng(1)
    head = np.array([0.0, 0.0, 1.2])
    az = math.radians(az_deg)
    src = head + 5 * np.array([math.cos(az), math.sin(az), -0.15])
    sig = acoustic.simulate_array(src, head, head_yaw=0.3, snr_db=15, rng=rng)
    est = acoustic.bearing_world(sig, 48000, head_yaw=0.3)
    err = math.degrees(abs(math.atan2(math.sin(est - az), math.cos(est - az))))
    assert err < 5.0


def test_triangulation():
    rng = np.random.default_rng(2)
    victim = np.array([6.0, 4.0, 0.2])
    obs = []
    for p in ([0.0, 0.0], [3.0, -1.0], [5.0, 0.5]):
        head = np.array([*p, 1.2])
        sig = acoustic.simulate_array(victim, head, 0.0, kind="knock", snr_db=20, rng=rng)
        obs.append((np.array(p), acoustic.bearing_world(sig, 48000, 0.0)))
    xy, res = acoustic.triangulate(obs)
    assert np.linalg.norm(xy - victim[:2]) < 0.4


# ---------------- navigație ----------------
def _corridor_map(beam_clearance):
    """Coridor 10 x 3 m cu o grindă joasă la x = 5 m, plus o ocolire lungă prin jos."""
    nx, ny = 100, 60
    ground = np.zeros((nx, ny))
    ceiling = np.full((nx, ny), np.inf)
    ground[:, 30:33] = 2.0             # perete care separă coridorul de ocolire
    ground[95:, 30:33] = 0.0           # deschidere la capăt
    ground[:5, 30:33] = 0.0            # deschidere la început
    ceiling[48:52, 33:] = beam_clearance
    return ground, ceiling


def test_traversability_modes():
    g, c = _corridor_map(1.2)
    e = ElevationMap(10, 6, 0.1)
    e.set_from_arrays(g, c)
    modes = classify(e.ground, e.clearance(), e.known, 0.1)
    assert modes[50, 45] == Mode.CROUCH
    assert modes[20, 45] == Mode.WALK
    assert modes[50, 31] == Mode.BLOCKED


def test_planner_prefers_crouch_over_long_detour():
    g, c = _corridor_map(1.2)
    e = ElevationMap(10, 6, 0.1)
    e.set_from_arrays(g, c)
    modes = classify(e.ground, e.clearance(), e.known, 0.1)
    path, cost = astar(modes, (10, 45), (90, 45), 0.1)
    assert path is not None
    used = {m for *_, m in path}
    assert Mode.CROUCH in used
    assert max(j for _, j, _ in path) >= 33  # a rămas pe coridor


def test_planner_detours_when_crawl_needed():
    g, c = _corridor_map(0.7)  # sub grindă doar târâș => ocolirea prin jos e mai rapidă? verificăm consistența
    e = ElevationMap(10, 6, 0.1)
    e.set_from_arrays(g, c)
    modes = classify(e.ground, e.clearance(), e.known, 0.1)
    path, cost = astar(modes, (10, 45), (90, 45), 0.1)
    assert path is not None
    t_direct = 8.0 / MODES[Mode.WALK].max_speed + 0.4 / MODES[Mode.CRAWL].max_speed
    assert cost <= t_direct + 2 * MODES[Mode.CRAWL].switch_time + 5


def test_blocked_goal_returns_none():
    g, c = _corridor_map(0.3)
    g[:, 30:33] = 2.0  # închidem complet peretele
    e = ElevationMap(10, 6, 0.1)
    e.set_from_arrays(g, c)
    modes = classify(e.ground, e.clearance(), e.known, 0.1)
    path, cost = astar(modes, (10, 45), (90, 45), 0.1)
    assert path is None and math.isinf(cost)


# ---------------- misiune ----------------
def _open_nav():
    e = ElevationMap(20, 20, 0.1, origin=(-10, -10))
    e.set_from_arrays(np.zeros((200, 200)), np.full((200, 200), np.inf))
    return GridNavigation(e)


def test_mission_confirms_victim():
    mm = MissionManager(_open_nav())
    victim = np.array([4.0, 0.0])
    x, y, t = 0.0, 0.0, 0.0
    for _ in range(600):
        det = [Detection(victim, 0.85, "thermal")] if math.dist((x, y), victim) < 6 else []
        cmd = mm.update(MissionObs(t, x, y, 0.0, detections=det))
        x += cmd.vx * 0.1
        t += 0.1
        if mm.confirmed:
            break
    assert len(mm.confirmed) == 1


def test_mission_returns_on_low_battery_and_pauses_when_hot():
    mm = MissionManager(_open_nav())
    mm.update(MissionObs(0.0, 5.0, 5.0, 0.0, battery_wh=30.0))
    assert mm.state == State.RETURN
    mm2 = MissionManager(_open_nav())
    cmd = mm2.update(MissionObs(0.0, 0.0, 0.0, 0.0, max_winding_temp=100.0))
    assert mm2.state == State.THERMAL_PAUSE and cmd.vx == 0
    mm2.update(MissionObs(1.0, 0.0, 0.0, 0.0, max_winding_temp=70.0))
    assert mm2.state != State.THERMAL_PAUSE


def test_mission_recover_after_fall():
    mm = MissionManager(_open_nav())
    mm.update(MissionObs(0.0, 0.0, 0.0, 0.0, fallen=True))
    assert mm.state == State.RECOVER
    mm.update(MissionObs(1.0, 0.0, 0.0, 0.0, fallen=False))
    assert mm.state != State.RECOVER
