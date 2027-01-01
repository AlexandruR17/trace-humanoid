import json
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from sar.mission.commands import parse
from sar.mission.compare import Exposure, section, summary
from sar.perception.hazards import HazardField

ROOT = Path(__file__).resolve().parents[1] / "isaac/trace_isaac"


def load(package, path, name):
    import importlib

    pkg = types.ModuleType(package)
    pkg.__path__ = [str(path)]
    sys.modules[package] = pkg
    return importlib.import_module(f"{package}.{name}")


@pytest.mark.parametrize("text, what", [
    ("TRACE, oprește-te", "stop"), ("nu te opri", "continua"), ("Continuă misiunea", "continua"), ("câte victime ai găsit?", "victime"),
    ("e periculos aici?", "pericole"), ("unde ești", "unde"), ("arată camera salvatorului", "camera_salvator"),
    ("aprinde lanterna", "lanterna"), ("ce vreme e mâine", None), ("", None)])
def test_voice_commands(text, what):
    assert parse(text) == what


def test_exposure_counts_only_inside():
    cfg = types.SimpleNamespace(crouch_x=(-10, -5.5), crawl_x=(-4.5, -0.5), room_x=(-0.5, 7.5), room2_x=(7.75, 12.5), room_half_width=2.5)
    robot, man = Exposure(HazardField(cfg)), Exposure(HazardField(cfg))
    robot.add(-15, 0, 10.0)
    assert robot.inside == 0
    for _ in range(10):
        robot.add(10, 1, 1.0)
    man.add(10, 1, 2.0)
    s = summary(robot, [man], 2, 180.0)
    assert s["randuri"][0]["fara"] == 12 and s["randuri"][0]["cu"] == 2
    assert all(r["fara"] >= r["cu"] for r in s["randuri"]) and "Cu TRACE" in section(s)


def test_web_map_serves_new_points_and_refuses_other_sites():
    web = load("trace_web_test", ROOT / "tasks/mission", "web").WebMap(port=18765)
    try:
        web.add(np.array([[0, 0, 0], [0.01, 0, 0], [1, 2, 0.5]]))
        web.add(np.array([[1, 2, 0.5]]), 1)  # văzut deja
        a = json.loads(urllib.request.urlopen(web.url + "stare?p=0&l=0").read())
        assert a["total"] == 2 and len(a["puncte"]) == 8
        assert not json.loads(urllib.request.urlopen(web.url + "stare?p=2&l=0").read())["puncte"]

        def post(origin):
            return urllib.request.urlopen(urllib.request.Request(web.url + "comanda", b'{"text": "stop"}', {"Origin": origin}))

        assert post(web.url[:-1]).status == 200 and web.take() == [{"text": "stop"}]
        with pytest.raises(urllib.error.HTTPError):
            post("https://alt-site.example")
        assert web.take() == []
    finally:
        web.close()


def test_getup_goes_from_back_to_all_fours_and_gives_up_cleanly():
    mod = load("trace_getup_test", ROOT, "getup")
    names = [str(n) for n in np.load(mod.DATA)["names"]]
    g = mod.GetUp(names)
    assert np.allclose(g.mirror(g.mirror(g.back)), g.back)

    def run(gravity):
        g.start(np.zeros(len(names)))
        seen, last, jump, t = [], g.q.copy(), 0.0, 0.0
        while not g.done and t < 60:
            q = g.step(0.02, gravity(g.phase), np.zeros(3))
            jump, last, t = max(jump, np.abs(q - last).max()), q.copy(), t + 0.02
            if not seen or seen[-1] != g.phase:
                seen.append(g.phase)
        return seen, jump

    seen, jump = run(lambda p: (-1.0, 0.1, 0.0) if p == "ODIHNA" else (0.95, 0.0, 0.1))
    assert seen == ["ODIHNA", "INTOARCE", "RIDICA", "GATA"] and jump < 0.25  # fără salturi în ținte
    run(lambda p: (-1.0, 0.0, 0.0))
    assert g.failed


def test_drone_finds_the_sagged_roof_and_ignores_a_flat_one():
    weak_spot = load("trace_drone_test", ROOT / "tasks/mission", "drone").weak_spot
    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(-10, 14, 6000), rng.uniform(-2, 2, 6000), 5.8 + rng.normal(0, 0.03, 6000)]
    assert weak_spot(p) is None
    p[(p[:, 0] > -5.5) & (p[:, 0] < -4.5), 2] -= 1.0
    w = weak_spot(p)
    assert abs(w["x0"] + 5.5) < 0.3 and abs(w["x1"] + 4.5) < 0.3 and abs(w["adancime"] - 1.0) < 0.1


def test_aftershock_can_start_anywhere_on_the_route():
    pytest.importorskip("pxr")
    from pxr import Usd

    mod = load("trace_shock_test", ROOT / "tasks/mission", "aftershock")
    s = mod.Aftershock(Usd.Stage.CreateInMemory(), ((-0.5, 7.5), (7.75, 12.5)), 2.5, 2.3)
    for x in np.arange(-18, 13, 0.5):  # apăsat în curte, tasta R închidea Isaac
        s.start(x, 0.0, [(x, 0.0, 0.5)])
        for _ in range(3):
            s.update(1.0)
        assert s.xy[:, 0].min() > -0.5 and s.xy[:, 0].max() < 12.5
