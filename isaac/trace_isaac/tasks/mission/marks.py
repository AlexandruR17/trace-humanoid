"""Chenarul din jurul sursei calde, pe imaginea din „Camera robotului”, ca în raport.

Mărimea vine din ce a văzut camera termică: punctele calde din jurul urmei se adună de la un cadru la altul, iar chenarul le
cuprinde. Se desenează doar cât timp robotul chiar vede sursa (nu prin pereți).
"""
from __future__ import annotations

import math

import numpy as np

from .search import AIR, FAR, HFOV

YELLOW, GREEN, DARK, ORANGE = 0xFF00D6FF, 0xFF5FD04A, 0xFF1D1814, 0xFF2E86FF  # AABBGGRR
NEAR = 1.1  # [m] cât de departe de centrul urmei mai ține un punct cald de ea
VOXEL = 0.08  # [m]
MIN_PIXELS = 4


def label(track: dict) -> str:
    if track.get("preluat"):
        return f"VICTIMA {track.get('nr', '')}: PRELUATA"
    return {"victima": f"VICTIMA {track.get('nr', '')}".strip(), "respins": "RESPINS"}.get(track["state"], "CALD: VERIFIC")


class Marks:
    """Ce surse se văd acum și ce puncte are fiecare."""

    def __init__(self):
        self.cells: dict[int, dict[tuple, int]] = {}

    def update(self, tracks: list[dict], frame: dict) -> list[tuple[str, np.ndarray]]:
        hot = (frame["temps"] > AIR + 4.0) & (frame["range"] < FAR - 0.1)
        p = frame["points"][hot]
        out = []
        for tr in tracks:
            if tr["n"] < 2 or not len(p):
                continue
            mine = p[np.linalg.norm(p[:, :2] - tr["pos"], axis=1) < NEAR]
            if len(mine) < MIN_PIXELS:
                continue
            cells = self.cells.setdefault(id(tr), {})
            for c in {tuple(c) for c in np.round(mine / VOXEL).astype(int)}:
                cells[c] = cells.get(c, 0) + 1
            sure = [c for c, n in cells.items() if n > 1] or list(cells)  # un punct văzut o dată poate fi zgomot
            out.append((label(tr), np.array(sure) * VOXEL))
        return out


def rectangle(m: np.ndarray, points: np.ndarray, aspect: float = 1.6, pad: float = 0.02):
    """Chenarul punctelor în cadru: (u0, v0, u1, v1, distanța), din stânga sus; None dacă nu se văd. `m` = `camera_matrix`."""
    d = (points - m[3, :3]) @ m[:3, :3].T
    d = d[d[:, 2] < -0.1]
    if not len(d):
        return None
    k = math.tan(HFOV / 2)
    u, v = 0.5 - d[:, 0] / d[:, 2] / k / 2, 0.5 + d[:, 1] / d[:, 2] / k * aspect / 2
    u0, u1, v0, v1 = u.min() - pad, u.max() + pad, v.min() - pad * aspect, v.max() + pad * aspect
    u0, v0, u1, v1 = max(u0, 0.01), max(v0, 0.01), min(u1, 0.99), min(v1, 0.99)
    return None if u1 - u0 < 0.02 or v1 - v0 < 0.02 else (u0, v0, u1, v1, float(-np.median(d[:, 2])))


def unproject(m: np.ndarray, u: float, v: float, depth: float, aspect: float = 1.6) -> list[float]:
    """Punctul din lume care apare la (u, v), la distanța dată de cameră."""
    k = math.tan(HFOV / 2)
    d = np.array([(u - 0.5) * 2 * k * depth, (0.5 - v) * 2 * k / aspect * depth, -depth])
    return (m[3, :3] + d @ m[:3, :3]).tolist()


def corners(r) -> list[list[tuple[float, float]]]:
    """Cele patru colțuri ale chenarului, fiecare o linie frântă din trei puncte."""
    u0, v0, u1, v1, _ = r
    a = 0.25 * min(u1 - u0, (v1 - v0))
    return [[(u0, v0 + a), (u0, v0), (u0 + a, v0)], [(u1 - a, v0), (u1, v0), (u1, v0 + a)],
            [(u1, v1 - a), (u1, v1), (u1 - a, v1)], [(u0 + a, v1), (u0, v1), (u0, v1 - a)]]


class MarkLayer:
    """Stratul de desen de peste fereastra camerei. Liniile sunt puncte din lume, deci urmează camera și fereastra."""

    def __init__(self, window):
        import omni.ui as ui  # noqa: PLC0415
        from omni.ui import scene as sc  # noqa: PLC0415

        self.ui, self.sc, self.drawn = ui, sc, False
        with window.get_frame("trace.marks"):
            self.view = sc.SceneView()
        window.viewport_api.add_scene_view(self.view)

    def draw(self, m: np.ndarray, marks, aspect: float):
        if self.drawn:
            self.view.scene.clear()
        self.drawn = False
        for text, points in marks:
            r = rectangle(m, points, aspect)
            if r is None:
                continue
            self.drawn = True
            sc, at = self.sc, lambda u, v: unproject(m, u, v, r[4], aspect)  # noqa: B023
            ink = GREEN if text.endswith("PRELUATA") else ORANGE if text.startswith("OBSTACOL") else YELLOW
            with self.view.scene:
                for color, thick in ((DARK, 6), (ink, 3)):
                    for a, b, c in corners(r):
                        sc.Line(at(*a), at(*b), color=color, thickness=thick)
                        sc.Line(at(*b), at(*c), color=color, thickness=thick)
                v = r[1] - 0.015 if r[1] > 0.08 else r[1] + 0.07  # lângă marginea de sus, textul intră în chenar
                for color, off in ((DARK, 0.003), (ink, 0.0)):
                    with sc.Transform(transform=sc.Matrix44.get_translation_matrix(*at(r[0] + 0.005 + off, v + off))):
                        sc.Label(text, alignment=self.ui.Alignment.LEFT_BOTTOM, color=color, size=22)
