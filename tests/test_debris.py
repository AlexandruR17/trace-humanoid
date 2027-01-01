"""Cărămizile de pe jos (recunoaștere, ocolire) și raportul PDF."""
import importlib.util
import pathlib
import shutil

import numpy as np
import pytest

from sar.mission import pdf

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("trace_debris", ROOT / "isaac/trace_isaac/tasks/mission/debris.py")
debris = importlib.util.module_from_spec(spec)
spec.loader.exec_module(debris)


def scan(boxes, eye, ceiling=None, n=(96, 64)):
    """Un cadru de adâncime peste cutii drepte (centru, mărime), cu podea și, la cerere, tavan."""
    u = np.tan(np.radians(43.5)) * (1 - 2 * (np.arange(n[0]) + 0.5) / n[0])
    v = np.tan(np.radians(29)) * (1 - 2 * (np.arange(n[1]) + 0.5) / n[1])
    uu, vv = np.meshgrid(u, v)
    c, s = np.cos(np.radians(18)), np.sin(np.radians(18))
    d = np.stack([c + vv * s, uu, vv * c - s], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    eye, r = np.array(eye, float), np.full(len(d), 9.0)
    down, up = d[:, 2] < -1e-6, d[:, 2] > 1e-6
    r[down] = np.minimum(9, -eye[2] / d[down, 2])
    if ceiling is not None:
        r[up] = np.minimum(9, (ceiling - eye[2]) / d[up, 2])
    for center, size in boxes:
        with np.errstate(divide="ignore"):
            a, b = [(np.array(center) + k * np.array(size) / 2 - eye) / d for k in (-1, 1)]
        t0, t1 = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
        hit = (t0 <= t1) & (t0 > 0) & (t0 < r)
        r[hit] = t0[hit]
    return {"origin": eye, "range": r, "points": eye + d * r[:, None], "temps": np.full(len(d), 12.0)}


def test_recognises_a_brick_and_a_concrete_block():
    g = debris.Ground()
    boxes = [((1.6, 0.3, 0.0325), (0.12, 0.25, 0.065)), ((1.7, -0.6, 0.07), (0.3, 0.22, 0.14))]
    for _ in range(4):
        g.see(scan(boxes, (0, 0, 1.2)))
    kinds = {round(f["y"], 0) if abs(f["y"]) > 0.5 else 0: f["fel"] for f in g.found}
    assert kinds == {0: "cărămidă", -1: "bucată de beton"}


def test_flat_floor_and_low_ceiling_are_not_obstacles():
    """Tavanul de sub placă ajungea pe hartă ca obstacol și închidea tot drumul."""
    g = debris.Ground()
    for x in np.arange(0, 2, 0.25):
        g.see(scan([], (x, 0, 0.9), ceiling=1.15))
    assert g.occupied.mean() < 1e-4 and not g.found


@pytest.mark.parametrize("keep", [debris.WALK, debris.CRAWL])
def test_path_goes_around_a_brick_on_the_axis(keep):
    g = debris.Ground()
    brick = ((1.8, 0.05, 0.0325), (0.12, 0.25, 0.065))
    for _ in range(3):
        g.see(scan([brick], (0, 0, 1.2)))
    p = g.plan(0.0, 0.0, 0.0, keep)
    out = np.maximum(np.abs(p - brick[0][:2]) - np.array(brick[1][:2]) / 2, 0)
    assert np.hypot(*out.T).min() > keep - 0.08
    assert np.abs(p[:, 1]).max() < debris.SIDE


def test_warm_things_are_people_not_rubble():
    g = debris.Ground()
    f = scan([((1.6, 0, 0.05), (0.3, 0.2, 0.1))], (0, 0, 1.2))
    f["temps"][f["points"][:, 2] > 0.01] = 30.0
    for _ in range(3):
        g.see(f, cold=15.0)
    assert not g.found


def test_pdf_falls_back_when_the_drive_is_missing(tmp_path, capsys):
    blocked = tmp_path / "fisier"
    blocked.write_text("x")
    assert pdf.folder(str(blocked / "rapoarte"), "rezerva") == "rezerva"
    assert pdf.folder(str(tmp_path / "nou" / "rapoarte"), "rezerva").endswith("rapoarte")
    assert (tmp_path / "nou" / "rapoarte").is_dir()


def test_missing_browser_does_not_stop_the_mission(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pdf, "browser", lambda: None)
    page = tmp_path / "r.html"
    page.write_text("<p>x</p>")
    job = pdf.PdfReport(str(tmp_path / "o"), str(tmp_path), __import__("datetime").datetime(2027, 1, 1))
    job.make(str(page))
    job.close()
    assert "nu s-a putut face" in capsys.readouterr().out


@pytest.mark.skipif(pdf.browser() is None and not shutil.which("chromium"), reason="fără browser")
def test_pdf_is_written(tmp_path):
    page = tmp_path / "r.html"
    page.write_text("<meta charset=utf-8><p>Raport</p>", encoding="utf-8")
    job = pdf.PdfReport(str(tmp_path / "o"), str(tmp_path), __import__("datetime").datetime(2027, 1, 1))
    job.make(str(page))
    job.close()
    files = list((tmp_path / "o").glob("*.pdf"))
    assert len(files) == 1 and files[0].read_bytes()[:4] == b"%PDF"
