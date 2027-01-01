"""Fereastra de la final: cât s-au expus oamenii cu robotul și cât s-ar fi expus fără el."""
from __future__ import annotations

import numpy as np

from sar.mission.compare import number

from .hazard_panel import BACK, COLORS, GREY, TRACK, WHITE, _font

SIZE = (1100, 660)


def render(s: dict) -> np.ndarray:
    from PIL import Image, ImageDraw  # noqa: PLC0415

    w, h = SIZE
    im = Image.new("RGBA", SIZE, BACK + (255,))
    d = ImageDraw.Draw(im)
    big, mid, small = _font(40), _font(25), _font(20, False)
    n = s["victime"]
    d.text((36, 22), "Misiune îndeplinită", font=big, fill=WHITE)
    d.text((36, 74), f"{n} {'victimă preluată' if n == 1 else 'victime preluate'} în {s['durata'] // 60} min {s['durata'] % 60} s", font=mid, fill=COLORS[0])
    d.rectangle((560, 130, 580, 150), fill=COLORS[2])
    d.text((590, 127), "fără robot", font=small, fill=WHITE)
    d.rectangle((740, 130, 760, 150), fill=COLORS[0])
    d.text((770, 127), "cu TRACE", font=small, fill=WHITE)
    for i, r in enumerate(s["randuri"]):
        y, top = 172 + i * 86, max(r["fara"], 1e-9)
        d.text((36, y + 14), r["nume"], font=small, fill=WHITE)
        for k, (key, c) in enumerate((("fara", COLORS[2]), ("cu", COLORS[0]))):
            a, b = y + k * 32, y + k * 32 + 26
            d.rectangle((560, a, 880, b), fill=TRACK)
            d.rectangle((560, a, 560 + max(320 * r[key] / top, 2), b), fill=c)
            d.text((896, a - 1), f"{number(r[key])} {r['unitate']}", font=small, fill=WHITE)
    a, _, b = s["nota"].partition(", pe același")
    d.text((36, h - 54), a + ",", font=small, fill=GREY)
    d.text((36, h - 30), "pe același" + b, font=small, fill=GREY)
    return np.asarray(im)


class ResultPanel:
    def __init__(self, s: dict):
        import omni.ui as ui  # noqa: PLC0415

        img = np.ascontiguousarray(render(s))
        self.provider = ui.ByteImageProvider()
        self.window = ui.Window("Rezultatul misiunii", width=SIZE[0] * 3 // 4, height=SIZE[1] * 3 // 4 + 30)
        with self.window.frame:
            ui.ImageWithProvider(self.provider)
        self.provider.set_bytes_data(img.flatten().data, [img.shape[1], img.shape[0]])
