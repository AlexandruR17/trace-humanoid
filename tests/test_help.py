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
