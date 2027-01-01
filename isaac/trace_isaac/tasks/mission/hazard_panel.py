"""Fereastra „Pericole pentru om”: trei bare (gaz, monoxid de carbon, radiații) care se umplu după încăperea în care e robotul."""
from __future__ import annotations

import numpy as np

from sar.perception.hazards import HAZARDS, LEVELS

TITLE = "Pericole pentru om"
SIZE = (800, 360)
COLORS = ((52, 168, 83), (240, 165, 0), (220, 38, 38))
BACK, TRACK, WHITE, GREY = (18, 22, 28), (46, 53, 62), (240, 243, 246), (160, 170, 181)


def _font(size: int, bold: bool = True):
    from PIL import ImageFont  # noqa: PLC0415

    for name in (("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


class Drawing:
    """Desenul barelor, ca imagine; fără Isaac."""

    def __init__(self):
        self.big, self.mid, self.small = _font(30), _font(25), _font(18, False)

    def render(self, room: str, values, t: float) -> np.ndarray:
        from PIL import Image, ImageDraw  # noqa: PLC0415

        w, h = SIZE
        im = Image.new("RGBA", SIZE, BACK + (255,))
        d = ImageDraw.Draw(im)
        levels = [q.level(float(v)) for q, v in zip(HAZARDS, values)]
        worst = max(levels)
        d.text((24, 12), room[0].upper() + room[1:], font=self.big, fill=WHITE)
        word = LEVELS[worst].upper()
        tw = d.textlength(word, font=self.mid)
        if worst < 2 or t % 1.0 < 0.65:  # la pericol eticheta clipește
            d.rounded_rectangle((w - tw - 52, 12, w - 24, 50), 6, fill=COLORS[worst])
            d.text((w - tw - 38, 16), word, font=self.mid, fill=(0, 0, 0) if worst == 1 else WHITE)
        x0, x1 = 24, w - 24
        for i, (q, v, lev) in enumerate(zip(HAZARDS, values, levels)):
            y = 62 + i * 98
            d.text((x0, y), q.name, font=self.mid, fill=WHITE)
            d.text((x1, y), q.text(float(v)), font=self.mid, fill=COLORS[lev] if lev else WHITE, anchor="ra")
            top, bottom = y + 34, y + 60
            d.rounded_rectangle((x0, top, x1, bottom), 5, fill=TRACK)
            end = x0 + (x1 - x0) * q.fill(float(v))
            if end > x0 + 10:
                d.rounded_rectangle((x0, top, end, bottom), 5, fill=COLORS[lev])
            for f, limit in ((0.5, q.warn), (0.85, q.danger)):  # pragurile
                x = x0 + (x1 - x0) * f
                d.line((x, top - 3, x, bottom + 3), fill=WHITE, width=3)
                d.text((x, bottom + 5), f"{limit:g}", font=self.small, fill=GREY, anchor="mt")
        return np.asarray(im)


class HazardPanel:
    def __init__(self):
        import omni.ui as ui  # noqa: PLC0415

        self.drawing, self.provider, self.shown = Drawing(), ui.ByteImageProvider(), None
        self.window = ui.Window(TITLE, width=SIZE[0], height=SIZE[1] + 30)
        with self.window.frame:
            ui.ImageWithProvider(self.provider)

    def show(self, room: str, values, t: float):
        now = (room, *(q.text(float(v)) for q, v in zip(HAZARDS, values)), *(round(200 * q.fill(float(v))) for q, v in zip(HAZARDS, values)),
               t % 1.0 < 0.65 if any(q.level(float(v)) == 2 for q, v in zip(HAZARDS, values)) else 0)
        if now == self.shown:  # nu s-a schimbat nimic din ce se vede
            return
        self.shown = now
        img = np.ascontiguousarray(self.drawing.render(room, values, t))
        self.provider.set_bytes_data(img.flatten().data, [img.shape[1], img.shape[0]])
