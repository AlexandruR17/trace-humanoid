"""Evaluarea orientativă a riscului pentru salvatori, din ce măsoară robotul pe drum.

`RouteSurvey` adună măsurătorile lidarului de-a lungul drumului și le împarte pe zone (după înălțimea liberă);
`assess` dă fiecărei zone un punctaj din reguli simple, vizibile în raport. Robotul nu poate ști ce încarcă plăcile și cât
mai rezistă: rezultatul ajută la decizie, dar nu înlocuiește expertul în structuri și nici șeful intervenției.
Într-o clădire prăbușită nicio zonă nu primește „scăzut”.
"""
from __future__ import annotations

import math

import numpy as np

from ..perception.hazards import HAZARDS
from ..perception.hazards import LEVELS as HAZARD_LEVELS

LEVELS = ("mediu", "ridicat", "foarte ridicat")
OPEN = 2.6  # [m] mai sus de atât nu mai e tavanul parterului, ci golul spre etajele căzute
BINS = ((0.9, "târâre"), (1.45, "ghemuit"), (99.0, "în picioare"))
NOTE = ("Estimare orientativă, din măsurătorile robotului. Nu înlocuiește expertul în structuri. "
        "Decizia de intrare aparține șefului intervenției.")


class RouteSurvey:
    """`dome`: direcțiile razelor (N, 3); `far`: distanța raportată când raza nu atinge nimic."""

    def __init__(self, dome: np.ndarray, far: float):
        self.dome, self.far = dome, far
        self.up = dome[:, 2] > 0.86  # peste ~60°: tavanul de deasupra drumului
        self.steep = dome[:, 2] > 0.98  # aproape vertical: ce e chiar deasupra robotului
        self.side = (np.abs(dome[:, 2]) < 0.15) & (np.abs(dome[:, 1]) > 0.8)  # spre pereții laterali
        self.high = (dome[:, 2] > 0.35) & ~self.up
        self.rows: list[dict] = []

    def add(self, pos, ranges):
        p, r = np.asarray(pos, float), np.asarray(ranges)
        hit = r < self.far - 0.05
        pts = p + self.dome * r[:, None]
        up = self.up & hit
        side = self.side & hit
        self.rows.append({
            "pos": p, "ceiling": float(np.median(np.where(hit, pts[:, 2], math.inf)[self.steep])),
            "up": pts[up], "side": pts[side],
            "hang": float(np.sum(self.high & hit & (np.abs(pts[:, 1] - p[1]) > 1.2) & (pts[:, 2] > 1.2)) / self.high.sum()),
        })

    def zones(self, doorways: list[dict] | None = None) -> list[dict]:
        """Zonele parcurse, în ordine, cu măsurile lor. `doorways`: trecerile prin pereți ({x, latime}), din hartă."""
        def label(c):
            return "cer liber" if c > OPEN else next(n for lim, n in BINS if c < lim)

        groups: list[list[dict]] = []
        for row in self.rows:
            row["fel"] = label(row["ceiling"])
            if not groups or groups[-1][-1]["fel"] != row["fel"]:
                groups.append([])
            groups[-1].append(row)
        # o zonă mai scurtă de 0.25 m e trecerea dintre două zone, nu o zonă; bucățile de același fel se unesc
        span = [max(r["pos"][0] for r in g) - min(r["pos"][0] for r in g) for g in groups]
        merged: list[list[dict]] = []
        for g, s in zip(groups, span):
            if s < 0.25 and merged:
                continue
            if merged and merged[-1][-1]["fel"] == g[-1]["fel"]:
                merged[-1] += g
            else:
                merged.append(list(g))
        for door in doorways or []:  # camerele despărțite de un perete sunt zone diferite
            for i, g in enumerate(merged):
                a = [q for q in g if q["pos"][0] < door["x"]]
                b = [q for q in g if q["pos"][0] >= door["x"]]
                if a and b:
                    b[0]["usa"] = door["latime"]
                    merged[i:i + 1] = [a, b]
                    break
        out = []
        for i, g in enumerate(merged):
            x = [r["pos"][0] for r in g]
            up, side = np.vstack([r["up"] for r in g]), np.vstack([r["side"] for r in g])
            z = {"fel": g[0]["fel"], "nume": "", "x0": round(min(x), 1), "x1": round(max(x), 1), "inaltime": None, "inclinare": None,
                 "latime": None, "pereti": None, "atarna": float(np.median([r["hang"] for r in g])) if i == 0 else 0.0,
                 "langa_fisura": False,
                 "trecere": next((r["usa"] for r in g if "usa" in r), None)}
            if z["fel"] != "cer liber":
                keep = (up[:, 0] > z["x0"]) & (up[:, 0] < z["x1"])
                up = up[keep] if keep.sum() > 10 else up
                # razele care scapă prin fisură lovesc etajele de sus: se păstrează doar suprafața cea mai joasă
                up = up[up[:, 2] < np.percentile(up[:, 2], 25) + 0.25]
                a = np.c_[up[:, :2], np.ones(len(up))]
                ok = np.ones(len(up), bool)
                for _ in range(3):
                    n = np.linalg.lstsq(a[ok], up[ok, 2], rcond=None)[0]
                    res = np.abs(up[:, 2] - a @ n)
                    ok = res < max(3 * float(np.median(res)), 0.03)
                z["inaltime"] = round(float(np.percentile(up[:, 2], 3)), 2)
                z["inclinare"] = round(math.degrees(math.atan(math.hypot(n[0], n[1]))), 1)
                for s in (1, -1):  # peretele de pe fiecare parte: grupul de puncte cel mai depărtat
                    q = side[(s * side[:, 1] > 0.3) & (side[:, 0] > z["x0"]) & (side[:, 0] < z["x1"])]
                    if len(q) < 8:
                        continue
                    y = s * q[:, 1]
                    wall = y[np.abs(y - np.median(y[y >= np.median(y)])) < 0.25]
                    lo, hi = np.percentile(wall, [25, 75])
                    z["latime"] = (z["latime"] or 0.0) + float(np.percentile(wall, 10))
                    z["_rug"] = max(z.get("_rug", 0.0), float(hi - lo) / 1.35)
                if "_rug" in z:
                    z["pereti"] = "moloz" if z.pop("_rug") > 0.02 else "zidărie întreagă"
                    z["latime"] = round(z["latime"], 1)
            out.append(z)
        for a, b in zip(out, out[1:]):  # placa se termină într-o fisură deschisă
            if b["fel"] == "cer liber" and b is not out[-1]:
                a["langa_fisura"] = True
            if a["fel"] == "cer liber" and a is not out[0]:
                b["langa_fisura"] = True
        return out


def _m(x, unit: str = " m") -> str:
    return f"{x}".replace(".", ",") + unit


AFTERSHOCK_DO = "un observator la intrare și semnal de retragere; după fiecare replică se reface evaluarea"
HAZARD_DO = {
    "gaz": "se închid gazul și curentul, se aerisește; fără scântei, motoare sau telefoane",
    "co": "aparat de respirat izolant",
    "rad": "dozimetru la fiecare salvator, timp scurt în zonă; se cheamă echipa CBRN",
}


def assess(zones: list[dict], stability: list[dict] | None = None, detector=None, replica: dict | None = None,
           drona: dict | None = None) -> dict:
    """Adaugă fiecărei zone `puncte`, `risc`, `motive`, `masuri` și întoarce evaluarea întregului drum.

    `detector`: `sar.perception.hazards.Detector`, cu valorile măsurate pe traseu (gaz, CO, radiații).
    `replica`: {"t": secunda, "deplasare_mm"} dacă a fost o replică seismică cât robotul era înăuntru.
    `drona`: {"slab": {x0, x1, adancime} sau None}, locul lăsat din acoperiș găsit de dronă."""
    done, rooms = [], 0
    for i, z in enumerate(zones):
        pts, why, do = 0, [], []

        def rule(cond, p, reason, measure=None):
            nonlocal pts
            if cond:
                pts += p
                why.append(reason)
                if measure and measure not in do:
                    do.append(measure)

        h = z["inaltime"]
        covered = z["fel"] != "cer liber"
        rule(covered and h < 0.9, 3, f"gol foarte jos ({_m(h)}): retragerea e lentă",
             "un singur salvator odată sub placă, cu coardă de siguranță")
        rule(covered and 0.9 <= (h or 0) < 1.45, 2, f"gol jos ({_m(h)})", "cel mult doi salvatori odată sub placă")
        rule(z["pereti"] == "moloz", 2, "placa se sprijină pe moloz, nu pe pereți",
             "sprijinire cu popi metalici înainte de intrare")
        rule(z["langa_fisura"], 1, "placa e întreruptă de o fisură deschisă", "nu se staționează la marginea fisurii")
        rule((z["inclinare"] or 0) > 3, 2, f"placă înclinată ({_m(z['inclinare'], '°')})", "se verifică dacă placa alunecă")
        rule(z["trecere"], 1, f"intrare printr-un perete spart (trecere de {_m(z['trecere'])})",
             "marginile spărturii se sprijină; nu se lărgește fără expert")
        rule(z["atarna"] > 0.08, 2, "plăci rupte care atârnă lateral", "acces doar pe axa intrării, zona laterală închisă")
        rule(covered and h >= 1.45, 1, "etaje căzute deasupra; tavanul e întreg", "se lucrează lângă pereți, cu ieșirea liberă")
        rule(not covered and i > 0, 3, "fisură deschisă spre etajele căzute: pot cădea bucăți", "se trece repede, cu casca pusă")
        weak = (drona or {}).get("slab")
        rule(weak and i > 0 and z["x0"] < weak["x1"] and z["x1"] > weak["x0"], 1,
             f"acoperiș lăsat cu {_m(weak['adancime'])} deasupra (văzut de dronă)" if weak else "", "nu se staționează sub locul lăsat din acoperiș")
        rule(replica and covered, 2, "zguduită de o replică seismică în timpul recunoașterii", AFTERSHOCK_DO)
        hazards = detector.between(z["x0"], z["x1"]) if detector is not None else None
        for q in HAZARDS if hazards else ():
            v = hazards[q.key]
            rule(q.level(v) > 0, q.level(v), f"{q.name.lower()}: {q.text(v)} ({HAZARD_LEVELS[q.level(v)]})", HAZARD_DO[q.key])
        level = LEVELS[0 if pts <= 2 else 1 if pts <= 5 else 2]
        name = {"cer liber": "curtea" if i == 0 else "fisura", "ghemuit": "gol jos", "târâre": "gol foarte jos"}.get(z["fel"])
        rooms += name is None
        done.append({**z, "nume": name or f"camera {rooms}", "puncte": pts, "risc": level, "pericole": hazards, "motive": why, "masuri": do})
    worst = max(done, key=lambda z: z["puncte"]) if done else None
    stability = stability or []
    moved = max((s["deplasare_mm"] for s in stability), default=None)
    return {
        "zone": done, "risc_general": worst["risc"] if worst else None,
        "stabilitate": {
            "masuratori": len(stability), "deplasare_max_mm": moved,
            "text": "nemăsurată" if moved is None else
            f"{'fără mișcare peste 6 mm' if moved < 6 else 'TAVANUL SE MIȘCĂ'} în camere, în {len(stability)} opriri de "
            f"{stability[0]['durata']:.0f} s; sub plăcile joase nu s-a măsurat"},
        "replica": replica, "drona": drona, "nota": NOTE,
    }
