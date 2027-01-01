"""Replica simțită de robot, legătura radio și localizarea după pereți."""
import importlib.util
import math
from pathlib import Path

import numpy as np

from sar.mechatronics.state_estimator import Localization
from sar.navigation.scan_match import Frames, ScanMatcher
from sar.perception.radio_link import ORDER_LIMIT, RadioLink, lost, received

ROOT = Path(__file__).resolve().parents[1]
WALLS = [((0, -2), (9, -2)), ((9, -2), (9, 2)), ((9, 2), (0, 2)), ((0, 2), (0, -2)), ((3, -2), (3, -0.7)), ((6, 2), (6, 0.6)), ((7.5, -1.2), (8.3, -1.2))]


def scan(x, y, yaw, n=240, far=6.0):
    """Distanțele până la pereți, pe raze în toate direcțiile; punctele în reperul robotului."""
    a = np.linspace(-math.pi, math.pi, n, endpoint=False)
    d = np.stack([np.cos(a + yaw), np.sin(a + yaw)], 1)
    r = np.full(n, far + 1)
    for p, q in WALLS:
        e, w = np.subtract(q, p).astype(float), np.subtract(p, (x, y)).astype(float)
        den = d[:, 0] * e[1] - d[:, 1] * e[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t, s = (w[0] * e[1] - w[1] * e[0]) / den, (w[0] * d[:, 1] - w[1] * d[:, 0]) / den
        ok = (t > 0) & (s >= 0) & (s <= 1)
        r = np.where(ok & (t < r), t, r)
    return (np.stack([np.cos(a), np.sin(a)], 1) * r[:, None])[r < far]


def drive(match: bool, seed: int):
    """Două ture prin trei camere, cu encodere care măsoară cu 4 % prea mult (talpa se rostogolește)."""
    rng, dt = np.random.default_rng(seed), 0.02
    x, y, yaw, v = 1.0, 0.0, 0.0, np.zeros(2)
    e, m = Localization(x, y, yaw, seed), ScanMatcher((-2, 12), (-4, 4), seed)
    goals, worst = [(4.5, 0.0), (7.6, -0.2), (4.5, 0.0), (1.2, 0.0)] * 2, 0.0
    for i in range(int(110 / dt)):
        if not goals:
            break
        gx, gy = goals[0]
        err = (math.atan2(gy - y, gx - x) - yaw + math.pi) % (2 * math.pi) - math.pi
        rate, speed = float(np.clip(1.5 * err, -0.8, 0.8)), 0.5 * max(math.cos(err), 0.0) ** 3
        yaw += rate * dt
        new = speed * np.array([math.cos(yaw), math.sin(yaw)])
        x, y = x + new[0] * dt, y + new[1] * dt
        e.step(dt, (x, y), yaw, (new - v) / dt, rate, 1.04 * new)
        v = new
        if math.hypot(gx - x, gy - y) < 0.25:
            goals.pop(0)
        if i % 25 == 0 and match:
            local = scan(x, y, yaw) + rng.normal(0, 0.01, (1, 2))
            own = (e.s[0], e.s[1], e.s[4])
            fix = m.match(local, own)
            if fix is not None:
                e.correct(*fix)
            m.add(local, (e.s[0], e.s[1], e.s[4]))
        worst = max(worst, e.errors()["fuziune"])
    assert not goals
    return worst


def test_walls_keep_the_position_error_bounded():
    for seed in range(2):
        free, held = drive(False, seed), drive(True, seed)
        assert held < 0.12 and held < 0.5 * free, (free, held)


def test_a_long_corridor_does_not_invent_a_position_along_it():
    m = ScanMatcher((-20, 20), (-4, 4))
    line = np.linspace(-6, 6, 130)
    local = np.r_[np.c_[line, np.full(130, 1.0)], np.c_[line, np.full(130, -1.0)]]
    m.add(local, (0, 0, 0))
    long = np.r_[np.c_[np.linspace(-4, 4, 130), np.full(130, 1.0)], np.c_[np.linspace(-4, 4, 130), np.full(130, -1.0)]]
    pose, cov = m.match(long, (0.0, 0.1, 0.02))
    assert abs(pose[1]) < 0.03 and cov[0, 0] > 1.0 > cov[1, 1]


def test_frames_round_trip():
    f = Frames()
    f.set((1.0, 2.0, 0.5), (1.3, 1.8, 0.6))
    p = np.array([[2.0, 3.0, 0.4], [1.0, 2.0, 1.0]])
    assert np.allclose(f.to_true(f.to_own(p)), p) and np.allclose(f.to_own(p)[1, :2], (1.3, 1.8))


def test_radio_uses_the_drone_under_slabs_and_orders_always_arrive():
    assert received(10, 0) > received(10, 3) > received(40, 3) and lost(-70) < 0.01 < 0.95 < lost(-100)
    r, walls = RadioLink((-21, 0, 2)), lambda a, b: 9 if a[2] < 2 and b[2] < 5 else 3
    for _ in range(50):
        r.step(0.2, (5, 0, 1), None, walls)
    assert r.via == "direct" and r.loss > 0.5 and not all(r.frame() for _ in range(20))
    waits = []
    for _ in range(50):
        n = 1
        while not r.order(0.2):
            n += 1
        waits.append(0.2 * n)
    assert max(waits) <= ORDER_LIMIT + 1e-6
    for _ in range(20):
        r.step(0.2, (5, 0, 1), (5, 0, 9), walls)
    assert r.via == "drona" and r.loss < 0.05 and len(r.news) == 1


def test_ground_motion_is_strong_short_and_leaves_no_drift():
    spec = importlib.util.spec_from_file_location("aftershock", ROOT / "isaac/trace_isaac/tasks/mission/aftershock.py")
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    t = np.arange(-1, 8, 0.02)
    g = np.array([a.ground_acc(q) for q in t])
    flat = np.hypot(g[:, 0], g[:, 1])
    assert 0.6 * a.PEAK < flat.max() < 1.3 * a.PEAK and flat[(t < 0) | (t > a.TIME)].max() == 0
    assert np.abs(np.cumsum(g, 0) * 0.02).max() < 0.25 and np.linalg.norm(g.sum(0) * 0.02) < 0.08  # [m/s]
    assert not a.ground_acc(1.0, 0.0).any()
