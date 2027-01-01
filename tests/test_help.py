"""Ajutorul pentru victimă și raportul pentru salvatori: bătăi, respirație, prioritate, riscul clădirii, raport."""
import os
import sys
from datetime import datetime

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sar.mission.report import build, victims_in_order  # noqa: E402
from sar.mission.risk import assess  # noqa: E402
from sar.perception.acoustic import count_knocks, knock_reply  # noqa: E402
from sar.perception.breathing import Breathing, ChestModel, analyse, triage  # noqa: E402


@pytest.mark.parametrize("n", [0, 2, 3])
def test_count_knocks(n):
    rng = np.random.default_rng(n)
    for _ in range(5):
        sig = knock_reply([0.6 + 0.45 * i for i in range(n)], 16000, 3.0, 10.0, rng)
        assert count_knocks(sig, 16000) == n


def _measure(chest, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 16, 0.1)
    seen = np.array([chest.sample(x, rng) for x in t])
    return analyse(t, seen[:, 0], seen[:, 1])


@pytest.mark.parametrize("rate, amplitude", [(22, 0.005), (10, 0.002)])
def test_breathing_rate(rate, amplitude):
    for seed in range(10):
        b = _measure(ChestModel(rate=rate, amplitude=amplitude), seed)
        assert b.found and abs(b.rate - rate) < 1.0


def test_no_breathing_without_motion():
    assert sum(_measure(ChestModel(amplitude=0.0), s).found for s in range(200)) <= 4


def test_triage_priorities():
    assert triage(True, Breathing(20.0, 0.009, 80.0, True))[0] == "galben"
    assert triage(False, Breathing(20.0, 0.009, 80.0, True))[0] == "roșu"
    assert triage(True, Breathing(36.0, 0.009, 80.0, True))[0] == "roșu"
    level, why = triage(False, Breathing(0.0, 0.0, 0.0, False))
    assert level == "roșu"  # robotul nu declară pe nimeni mort
    assert "deced" not in why and "mort" not in why


def _zone(kind, x0, x1, h, **more):
    base = {"fel": kind, "x0": x0, "x1": x1, "inaltime": h, "inclinare": 0.0 if h else None, "latime": 3.0 if h else None,
            "pereti": "moloz" if h and h < 1.5 else "zidărie întreagă" if h else None, "atarna": 0.0,
            "langa_fisura": False, "trecere": None}
    return {**base, **more}


ZONES = [_zone("cer liber", -17.0, -10.0, None), _zone("ghemuit", -10.0, -5.5, 1.13),
         _zone("cer liber", -5.5, -4.5, None), _zone("târâre", -4.5, -0.5, 0.73, langa_fisura=True),
         _zone("în picioare", -0.5, 7.5, 2.28)]


def test_low_space_is_riskier():
    risk = assess(ZONES, None)
    pts = [z["puncte"] for z in risk["zone"]]
    assert pts[3] == max(pts) and pts[1] > pts[4]
    assert [z["nume"] for z in risk["zone"]] == ["curtea", "gol jos", "fisura", "gol foarte jos", "camera 1"]
    assert risk["risc_general"] == risk["zone"][3]["risc"]
    assert "expert" in risk["nota"]


def test_report_is_one_page_with_everything():
    found = [{"tip": "victima 1", "x": 4.0, "y": 0.5, "temperatura": 34.0, "raspunde": True, "prioritate": "galben",
              "motiv": "răspunde", "batai": 2, "respiratie": 22.0, "miscare_mm": 10.0, "lasat": "pachet de ajutor"},
             {"tip": "victima 2", "x": 9.5, "y": 1.5, "temperatura": 30.0, "raspunde": False, "prioritate": "roșu",
              "motiv": "nu răspunde", "batai": 0, "respiratie": 10.0, "miscare_mm": 4.0, "lasat": "lumină"}]
    assert victims_in_order(found)[0]["tip"] == "victima 2"  # roșu înaintea celui galben
    exits = [{"victima": 2, "prioritate": "roșu", "drum": np.array([[0.0, 0.0], [9.0, 0.5]]), "loc": (9.5, 1.5)}]
    grid = (0.0, -2.5, 0.1, [[False] * 50] * 120, [[True] * 50] * 120)
    shot = {"text": "văzută de robot", "x": 7.5, "y": 0.5, "t": 90.0, "semn": (0.5, 0.6), "color": "data:image/jpeg;base64,AA"}
    photos = [{**shot, "cheie": "zona", "x": -2.0, "semn": None, "termic": None}, {**shot, "cheie": "victima 2", "termic": None}]
    html = build(datetime(2027, 1, 1, 10, 0), assess(ZONES, None), found, [(-17.0, 0.0), (0.0, 0.0)], grid, exits, 200.0,
                 photos, [(0.0, "start"), (65.0, "victima 1 răspunde")])
    for word in ("ROȘU", "GALBEN", "gol foarte jos", "expert", "TRACE-20270101-1000", "SIMULARE", "Foto F2", "cadru indisponibil", "01:05"):
        assert word.lower() in html.lower()
    assert "http://" not in html.replace("http://www.w3.org", "")


def test_hazards_follow_the_room():
    from types import SimpleNamespace

    from sar.perception.hazards import CO, GAS, RAD, Detector, HazardField

    cfg = SimpleNamespace(crouch_x=(-10.0, -5.5), crawl_x=(-4.5, -0.5), room_x=(-0.5, 7.5), room2_x=(7.75, 12.5), room_half_width=2.5)
    det = Detector(HazardField(cfg))
    alerts = []
    for x in np.r_[np.arange(-17, 4, 0.1), np.full(150, 4.0), np.arange(4, 9.5, 0.1), np.full(150, 9.5)]:
        alerts += [(h.key, level) for h, level, _ in det.step(x, 0.3, 0.2)]
    room1, room2, yard = det.between(0, 7.5), det.between(7.8, 12), det.between(-17, -10)
    assert room1["gaz"] > 2 * room2["gaz"] and room2["co"] > room1["co"] and room2["rad"] > RAD.warn > room1["rad"]
    assert all(h.level(yard[h.key]) == 0 for h in (GAS, CO, RAD))
    assert len(alerts) == len(set(alerts)) and ("gaz", 1) in alerts and ("rad", 1) in alerts
    for h in (GAS, CO, RAD):  # bara crește cu valoarea și trece prin praguri unde sunt desenate
        fills = [h.fill(v) for v in np.linspace(0, 3 * h.danger, 200)]
        assert all(b >= a for a, b in zip(fills, fills[1:])) and fills[0] == 0 and fills[-1] <= 1
        assert h.fill(h.warn) == pytest.approx(0.5) and h.fill(h.danger) == pytest.approx(0.85)
    risk = assess([dict(z) for z in ZONES], None, det)
    assert risk["zone"][4]["puncte"] > assess(ZONES, None)["zone"][4]["puncte"]
    assert any("gaz" in m for m in risk["zone"][4]["masuri"])


def test_victim_frame_fits_the_warm_body():
    import importlib
    import sys
    import types
    from pathlib import Path

    pkg = types.ModuleType("trace_marks_test")  # fără `trace_isaac/__init__.py`, care cere Isaac
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "isaac/trace_isaac/tasks/mission")]
    sys.modules["trace_marks_test"] = pkg
    marks_mod, view_mod = (importlib.import_module(f"trace_marks_test.{n}") for n in ("marks", "robot_view"))
    Marks, rectangle, unproject = marks_mod.Marks, marks_mod.rectangle, marks_mod.unproject
    camera_matrix, project = view_mod.camera_matrix, view_mod.project

    m = camera_matrix((0.0, 0.0, 1.2), 0.3)
    assert project(m, unproject(m, 0.3, 0.7, 2.0)) == pytest.approx((0.3, 0.7))
    body = np.array([[3.0 + a, 0.6 + b, 0.15] for a in np.linspace(-0.8, 0.8, 12) for b in (-0.2, 0.2)])
    frame = {"points": body[None], "temps": np.full((1, len(body)), 30.0), "range": np.full((1, len(body)), 3.0)}
    track = {"n": 3, "pos": np.array([3.0, 0.6]), "state": "victima", "nr": 1}
    marks = Marks()
    marks.update([track], frame)
    (text, points), = marks.update([track], frame)
    r = rectangle(m, points)
    assert text == "VICTIMA 1"
    assert all(r[0] <= u <= r[2] and r[1] <= v <= r[3] for u, v in (project(m, q) for q in body))
    assert marks.update([track], {**frame, "temps": np.full((1, len(body)), 12.0)}) == []  # nu se mai vede: fără chenar


def test_faster_quad_gait_keeps_the_same_poses():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaac/trace_isaac"))
    from quad_gait import QuadGait

    names = [str(n) for n in np.load(Path(__file__).resolve().parents[1] / "isaac/trace_isaac/quad_gait.npz")["names"]]
    slow, fast = QuadGait(names), QuadGait(names, tempo=(1.3, 1.3, 1.15))
    for g in (slow, fast):
        g.start(np.zeros(len(names)))
    assert fast.ends[-1] == pytest.approx(slow.ends[-1] / 1.3)
    assert fast.rise_time < slow.rise_time
    slow.v, fast.v = 0.2, 0.26  # aceeași lungime a pasului, pași mai deși
    slow.phase = fast.phase = 0.3
    assert np.allclose(slow._lookup(), fast._lookup())


def test_foil_covers_the_body_and_lies_on_the_floor():
    import importlib
    import sys
    import types
    from pathlib import Path

    pytest.importorskip("trimesh")
    pkg = types.ModuleType("trace_aid_test")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "isaac/trace_isaac/tasks/mission")]
    sys.modules["trace_aid_test"] = pkg
    aid = importlib.import_module("trace_aid_test.first_aid")
    rng = np.random.default_rng(0)
    a = rng.uniform(0, np.pi, 6000)  # trunchi: jumătate de cilindru cu raza de 15 cm
    body = np.c_[rng.uniform(0, 1.2, 6000), 2 + 0.15 * np.cos(a), 0.15 * np.sin(a)]
    xs, ys, z = aid.drape(body, 0.0, 1.2, rng)
    top = z[np.round(body[:, 0] / aid.CELL).astype(int), np.round((body[:, 1] - ys[0]) / aid.CELL).astype(int)]
    assert (top > body[:, 2] - 0.02).all() and z.max() < 0.25  # peste corp, fără să iasă prin folie
    assert z[:, [0, -1]].max() < 0.06 and z.min() > 0  # marginile ajung pe podea


def test_rescuers_reach_victims_one_at_a_time_under_the_low_slab():
    import importlib
    import sys
    import types
    from pathlib import Path

    pkg = types.ModuleType("trace_resc_test")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "isaac/trace_isaac/tasks/mission")]
    sys.modules["trace_resc_test"] = pkg
    r = importlib.import_module("trace_resc_test.rescuers")
    gap = (r.UP_X - r.LOW_X) / r.SPEED["taras"] + 2.0
    drums = [np.array([[1.2, 0], [7.6, -1.2], [9.3, 0.6]]), np.array([[1.2, 0], [4.0, -0.35]])]
    men = [r.Walker(r.route(r.START[i], d), (9.5, 1.5), r.PROP_TIME + i * gap) for i, d in enumerate(drums)]
    t = 0.0
    while not all(m.done for m in men) and t < 60:
        for m in men:
            m.step(0.02)
        t += 0.02
        assert sum(-4.5 < m.xy[0] < -0.5 for m in men) <= 1
    assert t < 32
