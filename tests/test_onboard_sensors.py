"""Senzorii de la bord: tălpi, localizare, motoare, distanță prin praf, vibrații, lanțul de gaz."""
import numpy as np
import pytest

from sar.mechatronics.foot_force import Foot
from sar.mechatronics.gas_chain import GasChain
from sar.mechatronics.joint_health import JointHealth, readable
from sar.mechatronics.range_fusion import RangeFusion
from sar.mechatronics.state_estimator import Localization
from sar.mechatronics.vibration import LEAD, LOSS, NATURAL, SlabMonitor


def test_sole_finds_centre_of_pressure_from_four_cells():
    f = Foot()
    got = []
    for _ in range(50):
        f.step((0, 0, 300.0), 0.06 * 300, -0.01 * 300, 0.0, 0.02)
        got.append(f.cop)
    assert np.allclose(np.mean(got, 0), (0.06, 0.01), atol=0.002) and abs(f.load - 300) < 10


def test_slip_needs_load_speed_and_time():
    f = Foot()
    assert not any(f.step((0, 0, 20.0), 0, 0, 1.0, 0.02) for _ in range(20))  # talpa în aer
    assert not any(f.step((0, 0, 300.0), 0, 0, 0.1, 0.02) for _ in range(20))  # se rostogolește
    assert sum(f.step((90, 0, 300.0), 0, 0, 0.6, 0.02) for _ in range(20)) == 1  # anunță o singură dată


@pytest.mark.parametrize("seed", range(4))
def test_fusion_beats_each_sensor_alone(seed):
    k, dt, yaw, xy, v = Localization(0, 0, 0, seed), 0.02, 0.0, np.zeros(2), np.zeros(2)
    for i in range(int(150 / dt)):
        t = i * dt
        rate, speed = 0.3 * np.sin(0.2 * t), 0.0 if t % 30 > 24 else 0.5
        rate = 0.0 if speed == 0 else rate
        yaw += rate * dt
        new = speed * np.array([np.cos(yaw), np.sin(yaw)])
        k.step(dt, xy, yaw, (new - v) / dt, rate, new)
        xy, v = xy + new * dt, new
    e = k.errors()
    assert e["fuziune"] < 0.02 * k.path and e["fuziune"] < 0.5 * e["encodere"] < e["imu"]


def test_ultrasound_takes_over_in_dust():
    r = RangeFusion()
    clear = [r.step(1.5, 12.0) for _ in range(50)]
    assert np.std(clear) < 0.012 and r.weight > 0.4 and not r.blind
    dusty = [r.step(1.5, 12.0, 1.4) for _ in range(50)]
    assert r.blind and r.camera is None and abs(np.mean(dusty) - 1.5) < 0.01


def test_warning_comes_before_the_strong_shaking_without_false_alarms():
    for seed in range(6):
        m, alarms = SlabMonitor(seed), []
        for i in range(int(100 / 0.02)):
            t = i * 0.02
            s = 1.0 if 90 + LEAD <= t < 94 else 0.0
            if m.step(0.02, s, 90 <= t < 90 + LEAD):
                alarms.append(t)
        assert len(alarms) == 1 and 90 < alarms[0] < 90 + LEAD - 0.5


def test_natural_frequency_drops_after_damage():
    for seed in range(4):
        m = SlabMonitor(seed)
        for _ in range(1500):
            m.step(0.02)
        a = m.frequency()
        m.damaged()
        assert m.frequency() is None  # cere destul semnal nou
        for _ in range(1000):
            m.step(0.02)
        b = m.frequency()
        assert abs(a - NATURAL) < 0.15 and abs(b / a - (1 - LOSS)) < 0.03


def test_calibration_fixes_the_gas_reading():
    for seed in range(4):
        g = GasChain(seed)
        for _ in range(60):
            g.step(20.0, 0.2)
        assert abs(g.lie - 20) < 1.0 and abs(g.lie_raw - 20) > 4
        assert 0 < g.v_adc < 3.3 and 0 < g.code < 4096
    for _ in range(60):
        g.step(0.0, 0.2)
    assert g.lie < 0.1


def test_motors_warm_up_and_limit_the_speed():
    names = ["left_knee_joint", "right_elbow_pitch_joint", "left_five_joint"]
    j = JointHealth(names)
    assert len(j.names) == 2 and readable(names[0]) == "Genunchi stânga"
    soc = j.battery.soc
    assert j.step([40.0, 2.0, 0.0], [1.0, 0, 0], 0.02) == 1.0
    for _ in range(600):
        f = j.step([110.0, 2.0, 0.0], [0.5, 0, 0], 1.0)
    assert j.hottest == 0 and f < 1.0 and j.battery.soc < soc
