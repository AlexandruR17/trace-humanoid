"""Ce vede robotul: în dreapta ferestrei, camera de pe cap (color), iar sub ea imaginea termică și ultimul mesaj.

Camera e stabilizată (ca pe un suport mobil): privește mereu înainte, ușor în jos, și când trunchiul e culcat în patru
labe. Imaginea color e doar pentru operator; decizia se ia din imaginea termică și din adâncime (`search.py`).
"""
from __future__ import annotations

import math

import numpy as np

from .hazard_panel import TITLE as BARS
from .search import HFOV, PITCH

CAMERA = "/World/TraceVisual/camera_robot"
TITLE, TITLE_IR = "Camera robotului", "Camera termica"
SHARE = 0.36  # cât din lățimea imaginii principale ocupă


def _iron() -> np.ndarray:
    """Paletă termică: negru, violet, portocaliu, galben, alb."""
    stops = np.array([[0, 0, 10], [70, 0, 120], [190, 30, 100], [245, 120, 20], [255, 215, 50], [255, 255, 245]], float)
    x = np.linspace(0, len(stops) - 1, 256)
    rgb = np.stack([np.interp(x, np.arange(len(stops)), stops[:, i]) for i in range(3)], 1)
    return np.c_[rgb, np.full(256, 255)].astype(np.uint8)


def camera_matrix(pos, yaw: float, pitch: float = PITCH) -> np.ndarray:
    """Matrice USD (vectori rând): camera privește spre −z, cu y în sus."""
    fwd = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = right, np.cross(right, fwd), -fwd, pos
    return m


def project(m: np.ndarray, point, aspect: float = 1.6) -> tuple[float, float] | None:
    """Unde apare `point` în cadru: (u, v) între 0 și 1, din stânga sus; None dacă e în afara imaginii."""
    d = m[:3, :3] @ (np.asarray(point, float) - m[3, :3])
    if d[2] > -0.1:
        return None
    k = math.tan(HFOV / 2)
    u, v = 0.5 - d[0] / d[2] / k / 2, 0.5 + d[1] / d[2] / k * aspect / 2
    return (float(u), float(v)) if 0 < u < 1 and 0 < v < 1 else None


class RobotView:
    def __init__(self, stage, thermal: bool = True, size: tuple[int, int] = (800, 500)):
        import asyncio  # noqa: PLC0415

        import omni.kit.viewport.utility as vp  # noqa: PLC0415
        import omni.ui as ui  # noqa: PLC0415
        from pxr import Gf, UsdGeom  # noqa: PLC0415

        self._Gf, self._lut = Gf, _iron()
        cam = UsdGeom.Camera.Define(stage, CAMERA)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * size[1] / size[0])
        cam.CreateFocalLengthAttr(20.955 / 2 / math.tan(HFOV / 2))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.03, 500.0))
        self.op = cam.AddTransformOp()
        self.pos = self.dir = None
        self.matrix = np.eye(4)

        main = vp.get_active_viewport_window()
        self.window = vp.create_viewport_window(TITLE, width=size[0], height=size[1], camera_path=CAMERA)
        self.window.viewport_api.camera_path = CAMERA
        self.window.viewport_api.resolution = size
        self.aspect = size[0] / size[1]
        self.marks = self.layer = self.dust = None
        self.alpha, self.n, self.every, self.live, self.keep = 0, 0, 1, True, 0
        try:  # vălul de praf de pe obiectiv; desenat înaintea chenarelor, deci sub ele
            with self.window.get_frame("trace.praf"):
                self.dust = ui.Rectangle(style={"background_color": 0x00000000}, visible=False)
        except Exception as e:  # noqa: BLE001
            print(f"[TRACE] vălul de praf din camera robotului nu e disponibil ({type(e).__name__}: {e})")
        if thermal:
            from .marks import MarkLayer, Marks  # noqa: PLC0415

            try:
                self.marks, self.layer = Marks(), MarkLayer(self.window)
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] chenarul victimei nu se poate desena ({type(e).__name__}: {e})")
        self.provider = self.ir_window = self.label = None
        if thermal:
            self.provider = ui.ByteImageProvider()
            self.ir_window = ui.Window(TITLE_IR, width=size[0], height=size[1])
            with self.ir_window.frame, ui.VStack():
                ui.ImageWithProvider(self.provider)
                self.label = ui.Label("", height=44, word_wrap=True, style={"font_size": 18})
        asyncio.ensure_future(self._dock(ui, getattr(main, "title", None) or "Viewport"))

    async def _dock(self, ui, main_title: str):
        """Lipește ferestrele în dreapta; dacă nu se poate, rămân ferestre libere, care se pot trage cu mouse-ul."""
        import omni.kit.app  # noqa: PLC0415

        app = omni.kit.app.get_app()
        try:
            for _ in range(4):
                await app.next_update_async()
            names = (main_title, "Visualizer Viewport", "Viewport", "Viewport Next")
            main = next(w for w in (ui.Workspace.get_window(n) for n in names) if w and w.title != TITLE)
            pov = ui.Workspace.get_window(TITLE)
            pov.dock_in(main, ui.DockPosition.RIGHT, SHARE)
            await app.next_update_async()
            if self.ir_window is not None:
                ir, bars = ui.Workspace.get_window(TITLE_IR), ui.Workspace.get_window(BARS)
                ir.dock_in(pov, ui.DockPosition.BOTTOM, 0.6 if bars else 0.5)
                await app.next_update_async()
                if bars:
                    bars.dock_in(ir, ui.DockPosition.BOTTOM, 0.47)
                    await app.next_update_async()
            main.focus()
        except Exception as e:  # noqa: BLE001
            print(f"[TRACE] fereastra „{TITLE}” nu s-a putut lipi în dreapta ({type(e).__name__}: {e}); trage-o cu mouse-ul")

    def veil(self, a: float):
        """Cât din imagine acoperă praful, 0…1."""
        alpha = int(round(255 * min(max(a, 0.0), 0.9) / 4)) * 4
        if self.dust is None or alpha == self.alpha:
            return
        self.alpha = alpha
        self.dust.visible = alpha > 0
        self.dust.set_style({"background_color": alpha << 24 | 0x5C6D7A})  # AABBGGRR: bej închis

    def _pace(self):
        """Cu `every` = 2 fereastra se redesenează la jumătate din cadre, ca placa video să țină pasul; pozele o țin pornită."""
        self.n, self.keep = self.n + 1, max(self.keep - 1, 0)
        live = self.every == 1 or self.keep > 0 or self.n // 2 % self.every == 0
        if live != self.live:
            self.live = live
            self.window.viewport_api.updates_enabled = live

    def update(self, pos, yaw: float):
        """Mută camera; o netezire scurtă scoate tremuratul de la fiecare pas."""
        self._pace()
        pos, d = np.asarray(pos, float), np.array([math.cos(yaw), math.sin(yaw)])
        if self.pos is None or np.linalg.norm(pos - self.pos) > 1.0:
            self.pos, self.dir = pos, d
        self.pos = self.pos + 0.4 * (pos - self.pos)
        self.dir = self.dir + 0.25 * (d - self.dir)
        m = self.matrix = camera_matrix(self.pos, math.atan2(self.dir[1], self.dir[0]))
        self.op.Set(self._Gf.Matrix4d(m.tolist()))

    def capture(self, path: str):
        """Salvează ce se vede în fereastra camerei; fișierul apare după câteva cadre."""
        from omni.kit.viewport.utility import capture_viewport_to_file  # noqa: PLC0415

        self.keep = 50
        self._pace()
        capture_viewport_to_file(self.window.viewport_api, path.replace("\\", "/"))

    def show_thermal(self, img: np.ndarray):
        if self.provider is None:
            return
        rgba = np.ascontiguousarray(np.repeat(np.repeat(self._lut[img], 5, 0), 5, 1))
        self.provider.set_bytes_data(rgba.flatten().data, [rgba.shape[1], rgba.shape[0]])

    def mark(self, tracks: list[dict], frame: dict, more=(), place=None):
        """Chenar în jurul surselor calde și al obstacolelor de pe jos (`more`) pe care robotul le vede acum."""
        if self.layer is None:
            return
        try:
            marks = [*more, *self.marks.update(tracks, frame)]
            if place is not None:  # robotul le are pe harta lui; camera e în locul adevărat
                marks = [(text, place(p)) for text, p in marks]
            self.layer.draw(self.matrix, marks, self.aspect)
        except Exception as e:  # noqa: BLE001  (desenul nu trebuie să oprească misiunea)
            self.layer = None
            print(f"[TRACE] chenarul victimei s-a oprit ({type(e).__name__}: {e})")

    def message(self, text: str):
        if self.label is not None:
            self.label.text = text
