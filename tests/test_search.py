"""Căutarea victimelor (isaac/trace_isaac/tasks/mission/search.py), fără Isaac: scenă mică + robot cinematic."""
import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _box(size, center, rpy=(0.0, 0.0, 0.0)):
    tf = trimesh.transformations.euler_matrix(*rpy)
    tf[:3, 3] = center
    return trimesh.creation.box(size, tf)


@pytest.fixture(scope="module")
def search():
    """Încarcă modulul cu o scenă de probă: două camere, un perete cu spărtură, un calorifer."""
    site = types.ModuleType("trace_mission_test.site")
    walls = [((12.5, 0.2, 2.3), (6.2, 2.6, 1.15)), ((12.5, 0.2, 2.3), (6.2, -2.6, 1.15)), ((0.2, 5.2, 2.3), (12.6, 0, 1.15)),
             ((0.25, 3.1, 2.3), (7.6, 1.05, 1.15)), ((0.25, 0.7, 2.3), (7.6, -2.25, 1.15)), ((0.2, 5.2, 2.3), (0, 0, 1.15))]
    site.box, site.OBSTACLES = _box, []
    site.site_parts = lambda cfg: [("perete", _box(*w)) for w in walls] + [("calorifer", _box((0.12, 1.0, 0.6), (12.42, -1.2, 0.45)))]
    pkg = types.ModuleType("trace_mission_test")
    pkg.__path__ = []
    sys.modules.update({"trace_mission_test": pkg, "trace_mission_test.site": site})
    path = ROOT / "isaac/trace_isaac/tasks/mission/search.py"
    spec = importlib.util.spec_from_file_location("trace_mission_test.search", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CFG = types.SimpleNamespace(victim_pos=(4.5, 0.6, 0.18), victim2_pos=(9.5, 1.55, 0.18))


def test_thermal_occlusion(search):
    head = search.SensorHead(CFG)
    assert head.look((1.0, 0.0, 1.2), 0.0)["temps"].max() > 20  # victima 1 e în câmpul vizual
    assert head.look((6.0, 1.0, 1.2), 0.0)["temps"].max() < 15  # victima 2 e după perete


def test_hearing(search):
    head = search.SensorHead(CFG)
    heard, _ = head.listen((1.0, 0.0, 1.2), 0.4)
    assert abs(heard - math.atan2(0.6, 2.8)) < math.radians(6)


def test_full_search(search):
    head = search.SensorHead(CFG, seed=3)
    brain = search.SearchBrain((0.2, 12.6), (-2.6, 2.6), lambda m: None)
    x, y, a, v, t, dt = 0.9, 0.0, 0.0, 0.0, 0.0, 0.05
    while not brain.done and t < 200:
        if round(t / dt) % 10 == 0:
            brain.see(head.look((x, y, 1.2), a), (x, y, a), t)
        vx, wz = brain.step((x, y, a), t, lambda: head.listen((x, y, 1.2), a))
        v += (vx - v) * dt / 0.35
        x, y, a, t = x + v * math.cos(a) * dt, y + v * math.sin(a) * dt, a + wz * dt, t + dt
    found = {(r["tip"].split()[0], r["raspunde"]): (r["x"], r["y"]) for r in brain.report()}
    assert brain.done and set(found) == {("victima", True), ("victima", False), ("sursă", False)}
    assert np.hypot(found["victima", True][0] - 4.5, found["victima", True][1] - 0.6) < 0.9
    assert np.hypot(found["victima", False][0] - 9.5, found["victima", False][1] - 1.55) < 0.9
