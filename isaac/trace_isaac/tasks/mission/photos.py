"""Cadrele din camera robotului care intră în raport: câte unul pe zonă și unul la fiecare sursă caldă verificată.

Cadrul color e chiar imaginea ferestrei „Camera robotului”, salvată de Isaac pe disc câteva cadre mai târziu; cel termic e
imaginea din care decide robotul. Cu `--fara_pov` rămân doar cele termice.
"""
from __future__ import annotations

import base64
import io
import os

import numpy as np

from .robot_view import _iron, project

# [m] x de la care se fotografiază zona și ce se vede
STATIONS = ((-14.5, "Fațada și intrarea, din curte"), (-9.2, "Sub prima placă căzută"), (-3.6, "Sub placa cea mai joasă"),
            (0.7, "Prima cameră, de la intrare"), (8.2, "A doua cameră, după spărtura din perete"))
WIDTH = 720  # [px] lățimea cadrelor din raport


class Photos:
    def __init__(self, folder: str, view=None):
        self.folder, self.view, self.items, self.next, self.seen = folder, view, [], 0, set()
        self.lut = _iron()[:, :3]
        os.makedirs(folder, exist_ok=True)

    def route(self, x: float, y: float, t: float):
        """Un cadru la intrarea în fiecare zonă."""
        if self.next < len(STATIONS) and x > STATIONS[self.next][0]:
            self._take("zona", STATIONS[self.next][1], x, y, t)
            self.next += 1

    def sources(self, tracks: list[dict], frame: dict | None, x: float, y: float, t: float):
        """Un cadru color și unul termic când robotul s-a hotărât ce e sursa caldă din fața lui."""
        for tr in tracks:
            if tr["state"] in ("victima", "respins") and id(tr) not in self.seen:
                self.seen.add(id(tr))
                man = tr["state"] == "victima"
                self._take(f"victima {tr['nr']}" if man else "sursă falsă",
                           "văzută de robot la identificare" if man else "sursă caldă care nu e om", x, y, t, tr["pos"], frame)

    def _take(self, key, text, x, y, t, target=None, frame=None):
        item = {"cheie": key, "text": text, "x": float(x), "y": float(y), "t": float(t), "fisier": None, "termic": None, "semn": None}
        name = os.path.join(self.folder, f"{len(self.items) + 1:02d}_{key.replace(' ', '_').replace('ă', 'a')}")
        if frame is not None:
            item["termic"] = self.lut[frame["img"]]
        if self.view is not None:
            try:
                self.view.capture(name + ".png")
                item["fisier"] = name + ".png"
                if target is not None:
                    item["semn"] = project(self.view.matrix, (target[0], target[1], 0.15 if key.startswith("victima") else 0.5))
            except Exception as e:  # noqa: BLE001  (poza nu trebuie să oprească misiunea)
                print(f"[TRACE] cadrul pentru raport nu s-a salvat ({type(e).__name__}: {e})")
        self.items.append(item)

    def collect(self) -> list[dict]:
        """Cadrele ca imagini incluse în pagină (`data:`), ca raportul să fie un singur fișier."""
        from PIL import Image  # noqa: PLC0415

        def uri(im):
            buf = io.BytesIO()
            im.convert("RGB").resize((WIDTH, round(WIDTH * im.height / im.width))).save(buf, "JPEG", quality=84)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

        out = []
        for it in self.items:
            color = None
            if it["fisier"]:
                try:
                    with Image.open(it["fisier"]) as im:
                        color = uri(im)
                except Exception as e:  # noqa: BLE001
                    print(f"[TRACE] cadrul {os.path.basename(it['fisier'])} lipsește din raport ({type(e).__name__}: {e})")
            heat = None if it["termic"] is None else uri(Image.fromarray(np.ascontiguousarray(it["termic"])))
            out.append({**{k: it[k] for k in ("cheie", "text", "x", "y", "t", "semn")}, "color": color, "termic": heat})
        return out
