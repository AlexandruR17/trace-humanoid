"""Căutarea victimelor în camerele de la parter: robotul nu știe unde sunt oamenii și nici câți sunt.

Tot modulul e numpy/scipy, fără Isaac, ca să poată fi testat separat (`tests/test_search.py`).

  SensorHead   camera de pe cap: trage raze prin geometria scenei (deci zidurile ascund ce e în spatele lor) și dă
               adâncimea + imaginea termică, prin `sar.perception.thermal_camera`; microfoanele, prin
               `sar.perception.acoustic`. Poziția robotului vine din simulare (nu există încă SLAM).
  SearchBrain  harta 2D din adâncime, urmele calde (candidații), explorarea și decizia: om / nu e om, răspunde / nu.

Decizia folosește doar ce dau senzorii: pozițiile adevărate ale victimelor sunt citite doar de simularea senzorilor.
"""
from __future__ import annotations

import math

import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from sar.perception.acoustic import bearing_world, knock_reply, simulate_array
from sar.perception.breathing import ChestModel
from sar.perception.thermal_camera import ThermalCamera, ThermalCameraConfig, detect_hot_blobs

AIR = 12.0  # [°C] în clădire
SKIN, CLOTHES, RADIATOR = 33.5, 27.0, 48.0
HFOV, VFOV, PITCH = math.radians(87), math.radians(58), math.radians(18)  # ca RealSense D435, înclinată în jos
FAR = 9.0  # [m]
DUST, DUST_EST = 0.12, 0.10  # atenuarea prin praf [1/m]: cea reală și cea presupusă de robot
# starea adevărată a victimelor; o citește doar simularea senzorilor
VITALS = [dict(conscious=True, chest=ChestModel(rate=22.0, amplitude=0.005)),
          dict(conscious=False, chest=ChestModel(rate=10.0, amplitude=0.002))]
TAGS = {"concret": 12.0, "mobilier": 12.8, "piele": SKIN, "haine": CLOTHES, "calorifer": RADIATOR}


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------------------------------------ scena și senzorii
def obb(mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centru, axe pe rânduri, jumătăți de dimensiuni) pentru o cutie făcută cu `site.box`."""
    v = np.asarray(mesh.vertices)
    e = trimesh.creation.box((1, 1, 1)).vertices
    c = v.mean(0)
    m = np.linalg.lstsq(e, v - c, rcond=None)[0]
    size = np.linalg.norm(m, axis=1)
    return c, m / size[:, None], size / 2


def person_boxes(x: float, y: float) -> list[tuple[str, tuple, tuple]]:
    """Un om întins pe spate, cu capul spre −x: (material, centru, dimensiuni)."""
    return [("piele", (x - 0.74, y, 0.11), (0.22, 0.17, 0.2)), ("haine", (x - 0.35, y, 0.12), (0.55, 0.42, 0.24)),
            ("haine", (x + 0.35, y, 0.12), (0.85, 0.34, 0.2)), ("piele", (x - 0.2, y - 0.34, 0.06), (0.35, 0.09, 0.09)),
            ("piele", (x - 0.2, y + 0.34, 0.06), (0.35, 0.09, 0.09))]


class SensorHead:
    def __init__(self, cfg, seed: int = 0, width: int = 96, height: int = 64):
        from .site import OBSTACLES, box, site_parts  # noqa: PLC0415

        self.rng = np.random.default_rng(seed)
        self.w, self.h = width, height
        items = [("calorifer" if k == "calorifer" else "mobilier" if k == "mobilier" else "concret", m)
                 for k, m in site_parts(cfg)]
        items += [("mobilier", box(s, c, (0, 0, yaw))) for c, s, yaw in OBSTACLES]
        for vx, vy, _ in (cfg.victim_pos, cfg.victim2_pos):
            items += [(tag, box(s, c)) for tag, c, s in person_boxes(vx, vy)]
        parts = [obb(m) for _, m in items]
        self.c, self.r, self.half = (np.array([p[i] for p in parts]) for i in range(3))
        self.temp = np.array([TAGS[t] + (self.rng.normal(0, 0.4) if t != "calorifer" else 0) for t, _ in items])
        self.radius = np.linalg.norm(self.half, axis=1)
        self.victims = [np.array(p[:2]) for p in (cfg.victim_pos, cfg.victim2_pos)]
        az, el = np.meshgrid(np.radians(np.arange(0, 360, 15)), np.radians([0, 6, 25, 40, 55, 70, 82, 90]))
        self.dome = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
        self.source = np.array([cfg.victim_pos[0] - 0.7, cfg.victim_pos[1], 0.2])  # victima 1 bate în moloz
        self.thermal = ThermalCamera(ThermalCameraConfig(out_width=width, out_height=height, air_temp=AIR,
                                                         dust_extinction=DUST, t_range=(8.0, 38.0)), seed)
        u = np.tan(HFOV / 2) * (1 - 2 * (np.arange(width) + 0.5) / width)
        v = np.tan(VFOV / 2) * (1 - 2 * (np.arange(height) + 0.5) / height)
        uu, vv = np.meshgrid(u, v)
        cp, sp = math.cos(PITCH), math.sin(PITCH)
        d = np.stack([cp + vv * sp, uu, vv * cp - sp], -1).reshape(-1, 3)  # x înainte, y stânga, z sus
        self.rays = d / np.linalg.norm(d, axis=1, keepdims=True)

    def _cast(self, o: np.ndarray, d: np.ndarray, far: float):
        """Distanța până la primul obiect și indicele lui (−1 = podeaua sau nimic)."""
        t = np.full(len(d), far)
        down = d[:, 2] < -1e-6
        t[down] = np.minimum(far, -o[2] / d[down, 2])
        idx = np.full(len(d), -1)
        v = self.c - o
        away = np.linalg.norm(v, axis=1)
        near = np.flatnonzero(away < far + self.radius)
        # fiecare obiect se verifică doar cu razele care trec pe lângă el: cele din conul sferei care îl cuprinde
        u = v[near] / np.maximum(away[near], 1e-9)[:, None]
        edge = np.sqrt(np.maximum(1.0 - (self.radius[near] / np.maximum(away[near], 1e-9)) ** 2, 0.0)) - 1e-6
        edge[away[near] <= self.radius[near]] = -2.0  # senzorul e în sferă: toate razele
        aim = (d @ u.T >= edge).T
        for i, mask in zip(near, aim):
            k = np.flatnonzero(mask)
            if not len(k):
                continue
            po, pd = self.r[i] @ (o - self.c[i]), d[k] @ self.r[i].T
            with np.errstate(divide="ignore", invalid="ignore"):
                q = 1.0 / pd
                a, b = (-self.half[i] - po) * q, (self.half[i] - po) * q
            t0, t1 = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
            hit = (t0 <= t1) & (t0 > 0.02) & (t0 < t[k])
            t[k[hit]], idx[k[hit]] = t0[hit], i
        return t, idx

    def look(self, pos, yaw: float) -> dict:
        """Un cadru: punctele lovite, distanțele, temperatura aparentă și imaginea termică pe 8 biți."""
        o = np.asarray(pos, float)
        c, s = math.cos(yaw), math.sin(yaw)
        d = self.rays @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        t, idx = self._cast(o, d, FAR)
        shape = (self.h, self.w)
        surface = np.append(self.temp, AIR)[idx].reshape(shape)  # indicele −1 (podeaua) cade pe ultima valoare
        temps, img = self.thermal.render_field(surface, t.reshape(shape))
        return {"points": (o + d * t[:, None]).reshape(*shape, 3), "range": t.reshape(shape), "temps": temps, "img": img,
                "origin": o}

    # --- lângă victimă și în sus (vezi `care.py` și `sar/mission/risk.py`)
    def add_box(self, size, center, yaw: float = 0.0):
        """Un obiect nou în scenă (pachetul lăsat): de acum îl vede și camera."""
        c, s = math.cos(yaw), math.sin(yaw)
        self.c = np.vstack([self.c, center])
        self.r = np.concatenate([self.r, [[[c, s, 0], [-s, c, 0], [0, 0, 1]]]])
        self.half = np.vstack([self.half, np.asarray(size) / 2])
        self.temp = np.append(self.temp, AIR)
        self.radius = np.append(self.radius, np.linalg.norm(np.asarray(size) / 2))

    def _facing(self, pos, yaw: float) -> int | None:
        """Victima din fața robotului, la cel mult 2.5 m."""
        d = [np.linalg.norm(v - pos[:2]) for v in self.victims]
        i = int(np.argmin(d))
        look = math.atan2(*(self.victims[i] - pos[:2])[::-1])
        return i if d[i] < 2.5 and abs(wrap(look - yaw)) < math.radians(60) else None

    def reply(self, pos, yaw: float, body, seconds: float) -> tuple[np.ndarray, int]:
        """Ce aude microfonul după întrebare: o victimă conștientă bate de două ori."""
        fs, i = 16000, self._facing(pos, yaw)
        self.spoken_to = i
        times = []
        if i is not None and VITALS[i]["conscious"]:
            times = [0.6, 1.02]
            body.sound("bataie_2", self.victims[i], 0.6)
        return knock_reply(times, fs, seconds, 14.0, self.rng), fs

    def speak(self, body) -> float:
        """Victima conștientă și vorbește; robotul doar transmite vocea, nu o înțelege."""
        return body.say("v_ajutor", self.victims[self.spoken_to]) if self.spoken_to is not None else 0.0

    def chest(self, pos, where, t: float) -> tuple[float, float] | None:
        """Abaterile distanțelor până la piept și până la podeaua de lângă el [m]; None dacă pieptul nu se vede."""
        i = int(np.argmin([np.linalg.norm(v - where) for v in self.victims]))
        o = np.asarray(pos, float)
        d = np.array([self.victims[i][0] - 0.35, self.victims[i][1], 0.24]) - o
        far = float(np.linalg.norm(d))
        hit, _ = self._cast(o, d[None] / far, FAR)
        return VITALS[i]["chest"].sample(t, self.rng) if far < 3.0 and hit[0] > far - 0.12 else None

    def breath_sound(self, body, where, seconds: float):
        i = int(np.argmin([np.linalg.norm(v - where) for v in self.victims]))
        body.breath(VITALS[i]["chest"].rate, seconds, self.victims[i], 0.5 if VITALS[i]["conscious"] else 0.25)

    def overhead(self, pos) -> np.ndarray:
        """Lidarul: distanțele pe razele `dome` (orizontale și în sus), cu 1 cm zgomot; FAR = cer liber."""
        t, _ = self._cast(np.asarray(pos, float), self.dome, FAR)
        return np.where(t < FAR, t + self.rng.normal(0, 0.01, len(t)), FAR)

    def walls(self, a, b, size: float = 0.0) -> int:
        """Câte obiecte reci sunt pe linia dreaptă dintre două puncte; `size`: doar plăcile și pereții de cel puțin atâția metri pe două laturi."""
        o, d = np.asarray(a, float), np.subtract(b, a).astype(float)
        cold = (self.temp < 20.0) & (np.sort(self.half, 1)[:, 1] * 2 >= size)
        po, pd = np.einsum("nij,nj->ni", self.r[cold], o - self.c[cold]), self.r[cold] @ d
        with np.errstate(divide="ignore", invalid="ignore"):
            p, q = (-self.half[cold] - po) / pd, (self.half[cold] - po) / pd
        t0, t1 = np.nanmax(np.minimum(p, q), 1), np.nanmin(np.maximum(p, q), 1)
        return int(((t0 <= t1) & (t1 > 0) & (t0 < 0.97)).sum())

    def listen(self, pos, yaw: float) -> tuple[float, float] | None:
        """(direcția sunetului în lume, raport semnal/zgomot dB), sau None dacă nu se aude nimic."""
        o = np.asarray(pos, float)
        d = self.source - o
        dist = float(np.linalg.norm(d))
        # fiecare obiect dintre robot și sursă atenuează; vocea și bătăile trec totuși prin moloz
        hits = self.walls(o, self.source)
        snr = 40.0 - 20 * math.log10(max(dist, 0.5)) - min(3.0 * hits, 15.0)
        if snr < 3.0:
            return None
        fs = 24000
        est = [bearing_world(simulate_array(self.source, o, yaw, kind="knock", fs=fs, snr_db=snr, rng=self.rng), fs, yaw)
               for _ in range(3)]
        return math.atan2(np.median(np.sin(est)), np.median(np.cos(est))), snr


# ------------------------------------------------------------------------------------------------ decizia
RES = 0.1  # [m] celula hărții
FREE, OCC = 1, 2
HARD, SOFT = 0.34, 0.65  # [m] distanța minimă și cea preferată față de obstacole
LOW_KEEP = 0.38  # [m] distanța dorită față de cărămizi
CONFIRM = 2.3  # [m] de aproape se decide ce e o sursă caldă
HUMAN = (28.0, 38.0)  # [°C] temperatura maximă a unui om, corectată cu praful
LISTEN_TIME, CONFIRM_TIME = 1.5, 1.0  # [s] pe loc
WALK, TURN = 0.65, 0.9  # [m/s], [rad/s] comenzile maxime în camere (politica e antrenată până la 0.8 și 1.0)
SAME = 1.3  # [m] două detecții mai apropiate sunt aceeași sursă
FAR_SOURCE, NEARBY = 4.0, 4.0  # [m, cu ocoliri] de la cât e „departe” o sursă și cât e „lângă el” un colț nevăzut
MIN_HIDDEN = 40  # [celule] 0.4 m²: mai puțin decât ocupă un om întins
BUDGET = 240.0  # [s] cel mult atât durează căutarea


class SearchBrain:
    """Primește poziția și cadrele senzorilor; întoarce viteza cerută. Unitatea de timp e timpul simulării."""

    def __init__(self, x_range: tuple[float, float], y_range: tuple[float, float], log=print,
                 sensors=None, body=None, asked: bool = False):
        self.sensors, self.body = sensors, body  # fără ele doar caută, nu se oprește să ajute
        self.care = None
        self.ground = None  # harta obstacolelor joase (`debris.Ground`): le ocolește, dar nu îi închid drumul
        self.asked = asked  # a strigat deja, cât se ridica
        self.stability: list[dict] = []  # cât s-a mișcat tavanul cât timp robotul a stat pe loc
        self.x0, self.y0 = x_range[0], y_range[0]
        self.shape = (int(round((x_range[1] - x_range[0]) / RES)), int(round((y_range[1] - y_range[0]) / RES)))
        self.hits = np.zeros(self.shape, int)  # voturi: + ocupat, − liber
        self.log = log
        self.tracks: list[dict] = []
        self.sound: float | None = None  # direcția auzită (în lume)
        self.sound_from = None
        self.phase, self.t_phase = "ASCULTA", 0.0
        self.path = np.zeros((0, 2))
        self.target: np.ndarray | None = None
        self.current: dict | None = None
        self.samples: list[float] = []
        self.samples_ok, self.t_still = False, 0.0  # în VERIFICA: e cu fața spre sursă, de la momentul t_still
        self.done, self.t0, self.t_plan = False, None, -9.0
        self.wait = 0.0
        self.unreachable: list[np.ndarray] = []
        self.best_d, self.t_progress = math.inf, 0.0

    # --- harta
    def cell(self, xy):
        return tuple(np.clip(((np.asarray(xy) - (self.x0, self.y0)) / RES).astype(int), 0, np.array(self.shape) - 1))

    def center(self, ij):
        return np.array([self.x0, self.y0]) + (np.asarray(ij, float) + 0.5) * RES

    def see(self, frame: dict, pose, t: float):
        """Actualizează harta și urmele calde dintr-un cadru."""
        p, r = frame["points"].reshape(-1, 3), frame["range"].reshape(-1)
        ok = r < min(FAR - 0.1, 7.0)
        ij = np.floor((p[:, :2] - (self.x0, self.y0)) / RES).astype(int)
        ok &= ((ij >= 0) & (ij < self.shape)).all(1)
        for mask, w in ((ok & (p[:, 2] < 0.10), -1), (ok & (p[:, 2] > 0.13) & (p[:, 2] < 1.4), 2)):
            seen = np.zeros(self.shape, bool)
            seen[tuple(ij[mask].T)] = True
            self.hits[seen] = np.clip(self.hits[seen] + w, -6, 8)
        i, j = self.cell(pose[:2])  # unde stă robotul e liber
        around = self.hits[max(0, i - 4): i + 5, max(0, j - 4): j + 5]
        around[around == 0] = -1

        for b in detect_hot_blobs(frame["temps"], AIR + 4.0, 5):
            x0, y0, x1, y1 = b["bbox"]
            win = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            hot = (frame["temps"][win] > AIR + 4.0) & (frame["range"][win] < FAR - 0.1)
            if not hot.any():
                continue
            where = np.median(frame["points"][win][hot], 0)[:2]
            d = float(np.median(frame["range"][win][hot]))
            tmax = float(np.percentile(frame["temps"][win][hot], 95))
            corrected = AIR + (tmax - AIR) * math.exp(DUST_EST * d)
            tr = min(self.tracks, key=lambda k: np.linalg.norm(k["pos"] - where), default=None)
            if tr is None or np.linalg.norm(tr["pos"] - where) > SAME:
                self.tracks.append({"pos": where, "n": 1, "temp": corrected, "dist": d, "state": "nou", "t": t})
                continue
            tr["n"] += 1
            tr["t"] = t
            if tr["n"] == 2 and tr["state"] == "nou":
                self.log(f"sursă caldă la {d:.1f} m, ({where[0]:.1f}, {where[1]:.1f}), ~{corrected:.0f} °C: merg să verific")
            if tr["state"] == "nou":
                if d < tr["dist"] + 0.3:  # de mai aproape = mai precis
                    tr["pos"], tr["dist"] = 0.5 * tr["pos"] + 0.5 * where, min(d, tr["dist"])
                tr["temp"] = corrected
                if tr is self.current and self.phase == "VERIFICA":
                    self.samples.append(corrected)

    # --- planificarea
    def _costs(self, xy):
        occ = self.hits > 0
        d = distance_transform_edt(~np.pad(occ, 1, constant_values=True))[1:-1, 1:-1] * RES
        i, j = self.cell(xy)
        ii, jj = np.indices(self.shape)
        near = np.hypot(ii - i, jj - j) * RES < 0.4
        ok = (d > HARD) | (near & ~occ)
        cost = 1 + 4 * np.clip((SOFT - d) / (SOFT - HARD), 0, 1.5) + 1.0 * (self.hits == 0)
        if self.ground is not None:
            low = self.ground.coarse(self.x0, self.y0, self.shape, RES)
            if low.any():
                dl = distance_transform_edt(~np.pad(low, 1))[1:-1, 1:-1] * RES
                cost = cost + 12 * (dl < LOW_KEEP) + 2 * np.clip((LOW_KEEP + 0.2 - dl) / 0.2, 0, 1)
        idx = np.arange(occ.size).reshape(self.shape)
        rows, cols, vals = [], [], []
        for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
            sa = (slice(0, self.shape[0] - a), slice(max(0, -b), self.shape[1] - max(0, b)))
            sb = (slice(a, self.shape[0]), slice(max(0, b), self.shape[1] + min(0, b)))
            m = ok[sa] & ok[sb]
            rows.append(idx[sa][m])
            cols.append(idx[sb][m])
            vals.append((0.5 * (cost[sa] + cost[sb]) * RES * math.hypot(a, b))[m])
        n = occ.size
        g = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        dist, pred = dijkstra(g, directed=False, indices=idx[i, j], return_predecessors=True)
        return dist.reshape(self.shape), pred, ok

    def _path(self, pred, ij, start):
        k, out = int(np.ravel_multi_index(ij, self.shape)), []
        s = int(np.ravel_multi_index(start, self.shape))
        while k >= 0 and k != s:
            out.append(self.center(np.unravel_index(k, self.shape)))
            k = int(pred[k])
        return np.array(out[::-1]).reshape(-1, 2)

    def plan(self, pose, t: float):
        """Alege următoarea țintă: întâi sursele calde neverificate, apoi marginea zonei văzute."""
        xy = np.array(pose[:2])
        dist, pred, ok = self._costs(xy)
        start = self.cell(xy)
        ii, jj = np.indices(self.shape)
        cx, cy = self.x0 + (ii + 0.5) * RES, self.y0 + (jj + 0.5) * RES
        best = None
        for tr in self.tracks:
            if tr["state"] != "nou" or tr["n"] < 2:
                continue
            r = np.hypot(cx - tr["pos"][0], cy - tr["pos"][1])
            ring = np.where((r > 1.25) & (r < CONFIRM - 0.3) & (self.hits < 0), dist, np.inf)
            k = np.unravel_index(np.argmin(ring), self.shape)
            if np.isfinite(ring[k]) and (best is None or ring[k] < best[0]):
                best = (ring[k], k, tr)
        hot = best
        if hot is None or hot[0] > FAR_SOURCE:  # o sursă departe așteaptă până termină ce a rămas de văzut lângă el
            best = None
            known = self.hits < 0
            unk = self.hits == 0
            parts, _ = label(unk)
            unk &= np.bincount(parts.ravel())[parts] >= MIN_HIDDEN  # unde nu încape un om nu mai caută
            nb = np.zeros_like(unk)
            nb[1:] |= unk[:-1]
            nb[:-1] |= unk[1:]
            nb[:, 1:] |= unk[:, :-1]
            nb[:, :-1] |= unk[:, 1:]
            lab, n = label(known & nb & ok & np.isfinite(dist), np.ones((3, 3)))
            for k in range(1, n + 1):
                cells = np.argwhere(lab == k)
                if len(cells) < 5:  # mai puțin de jumătate de metru: nu încape un om
                    continue
                c = cells[np.argmin(np.linalg.norm(cells - cells.mean(0), axis=1))]
                goal = self.center(c)
                if any(np.linalg.norm(goal - u) < 0.6 for u in self.unreachable):
                    continue
                score = dist[tuple(c)] + 1.2 * abs(wrap(math.atan2(*(goal - xy)[::-1]) - pose[2])) - 0.03 * len(cells)
                if self.sound is not None and not any(k["state"] == "victima" and k["aude"] for k in self.tracks):
                    score += 2.0 * abs(wrap(math.atan2(*(goal - xy)[::-1]) - self.sound))
                if hot is not None and dist[tuple(c)] > NEARBY:
                    continue
                if best is None or score < best[0]:
                    best = (score, tuple(c), None)
            best = best or hot
        if best is None:
            return False
        new = self.center(best[1])
        if self.target is None or np.linalg.norm(new - self.target) > 0.5:
            self.best_d, self.t_progress = math.inf, t
        self.path, self.target, self.current = self._path(pred, best[1], start), new, best[2]
        return True

    # --- automatul
    def _go(self, phase: str, t: float):
        self.phase, self.t_phase = phase, t

    def hold(self, dt: float):
        """Robotul a fost oprit (comandă, replică, cădere): timpul acesta nu se scade din timpul de căutare."""
        for name in ("t0", "t_phase", "t_plan", "t_progress", "t_still"):
            if getattr(self, name) is not None:
                setattr(self, name, getattr(self, name) + dt)

    def step(self, pose, t: float, hear) -> tuple[float, float]:
        """`pose` = (x, y, direcție); `hear()` întoarce ce aud microfoanele. Rezultat: (vx, wz)."""
        x, y, yaw = pose
        if self.t0 is None:
            self.t0 = self.t_phase = t
            self.entry = np.array(pose[:2], float)  # pe aici vor intra și salvatorii
        xy, dt = np.array([x, y]), t - self.t_phase
        if self.done:
            return 0.0, 0.0
        if self.phase == "ASCULTA":  # la intrarea în cameră: pe loc, în liniște
            if self.body is not None and dt == 0.0 and not self.asked:
                self.wait = self.body.say("r_asculta")
            if dt > LISTEN_TIME + self.wait:
                heard = hear()
                if heard:
                    self.sound, self.sound_from = heard[0], xy
                    self.log(f"aud bătăi din direcția {math.degrees(wrap(heard[0] - yaw)):+.0f}° față de mine")
                else:
                    self.log("nu aud nimic")
                self._go("CAUTA", t)
            return 0.0, 0.0
        if self.phase == "VERIFICA":
            tr = self.current
            err = wrap(math.atan2(*(tr["pos"] - xy)[::-1]) - yaw)
            if abs(err) > 0.25 and not self.samples_ok and dt < 6.0:  # întâi se întoarce cu fața spre sursă
                self.samples = []
                return 0.0, float(np.clip(1.8 * err, -TURN, TURN))
            if not self.samples_ok:
                self.samples_ok, self.t_still = True, t
            if (len(self.samples) < 3 or t - self.t_still < CONFIRM_TIME) and t - self.t_still < 4.0:
                return 0.0, 0.0
            self._decide(tr, xy, yaw, t, hear)
            self._go("CAUTA", t)
            if self.body is not None and tr["state"] == "victima":
                from .care import Care  # noqa: PLC0415

                self.care = Care(self, tr, self.sensors, self.body, t)
                self._go("AJUTOR", t)
            elif self.body is not None and tr["state"] == "respins":
                self.body.say("r_fals")
            return 0.0, 0.0
        if self.phase == "RETRAGERE":
            self.path = self.park
            if dt > 30.0 or np.linalg.norm(self.park[-1] - xy) < 0.2:
                self.path, self.done = np.zeros((0, 2)), True
                return 0.0, 0.0
            return self._follow(xy, yaw)
        if self.phase == "AJUTOR":
            if self.care.phase != "GATA":
                return self.care.step(pose, t)
            self.t0 += t - self.care.t_start  # timpul de ajutor nu se scade din timpul de căutare
            self.path, self.target, self.t_plan = np.zeros((0, 2)), None, -9.0
            self._go("CAUTA", t)
            return 0.0, 0.0

        # --- CAUTA: replanifică o dată pe secundă, apoi urmează drumul
        if t - self.t_plan > 1.0:
            self.t_plan = t
            if t - self.t0 > BUDGET or not self.plan(pose, t):
                why = "timpul de căutare s-a terminat" if t - self.t0 > BUDGET else "nu mai e nimic de văzut"
                self.log(f"căutare încheiată: {why}")
                self.park = self.parking(xy, self.entry) if self.body is not None else np.zeros((0, 2))
                self.done = not len(self.park)
                if not self.done:
                    self.log("mă dau la o parte din drumul salvatorilor")
                    self._go("RETRAGERE", t)
                return 0.0, 0.0
        if self.current is not None:
            d = np.linalg.norm(self.current["pos"] - xy)
            if d < CONFIRM and t - self.current["t"] < 1.5 or np.linalg.norm(self.target - xy) < 0.35:
                self.samples, self.samples_ok = [], False
                self._go("VERIFICA", t)
                return 0.0, 0.0
        # blocat: 12 s fără să se apropie de țintă
        left = np.linalg.norm(self.target - xy)
        if left < self.best_d - 0.15:
            self.best_d, self.t_progress = left, t
        if t - self.t_progress > 12.0 or (self.current is None and left < 0.3):
            self.unreachable.append(self.target)
            if self.current is not None:
                self.current["state"] = "neatins"
                self.log("nu ajung la sursa caldă; o trec în raport ca neverificată")
            self.t_plan, self.target = -9.0, None
            return 0.0, 0.0
        return self._follow(xy, yaw)

    def _follow(self, xy, yaw) -> tuple[float, float]:
        if not len(self.path):
            return 0.0, 0.0
        d = np.linalg.norm(self.path - xy, axis=1)
        k = int(np.argmin(d))
        while k < len(self.path) - 1 and d[k] < 0.55:  # punctul de urmărit, la ~0.55 m în față
            k += 1
        err = wrap(math.atan2(*(self.path[k] - xy)[::-1]) - yaw)
        left = np.linalg.norm(self.path[-1] - xy)  # încetinește spre capătul drumului și în curbe
        vx = 0.0 if abs(err) > 0.9 else min(WALK, 0.25 + 0.5 * left) * math.cos(err) ** 3
        return vx, float(np.clip(1.8 * err, -TURN, TURN))

    def aim(self, xy) -> np.ndarray:
        """Punctul spre care merge acum (pentru verificarea tavanului)."""
        if len(self.path):
            d = np.linalg.norm(self.path - np.asarray(xy), axis=1)
            return self.path[min(len(self.path) - 1, int(np.argmin(d)) + 8)]
        return np.asarray(xy, float)

    # --- pentru salvatori
    def rescue_paths(self, start, robot=None) -> list[dict]:
        """Drumurile de la intrarea în camere până lângă fiecare victimă, pe harta văzută de robot. `robot` = unde stă
        el acum (e ocolit). Listă de {victima, prioritate, drum}, întâi roșu; `drum` gol = nu se poate trece."""
        hits = self.hits
        if robot is not None:
            ii, jj = np.indices(self.shape)
            body = np.hypot(self.x0 + (ii + 0.5) * RES - robot[0], self.y0 + (jj + 0.5) * RES - robot[1]) < 0.3
            self.hits = np.where(body, 8, hits)
        try:
            dist, pred, _ = self._costs(start)
        finally:
            self.hits = hits
        out = []
        for tr in self.tracks:
            if tr["state"] != "victima":
                continue
            ii, jj = np.indices(self.shape)
            r = np.hypot(self.x0 + (ii + 0.5) * RES - tr["pos"][0], self.y0 + (jj + 0.5) * RES - tr["pos"][1])
            score = np.where((r > 0.6) & (r < 1.5) & (hits < 0), dist + 6.0 * np.abs(r - 0.9), np.inf)
            k = np.unravel_index(np.argmin(score), self.shape)
            path = self._path(pred, k, self.cell(start)) if np.isfinite(score[k]) else np.zeros((0, 2))
            if len(path) > 4:  # colțurile grilei se netezesc
                q = np.pad(path, ((2, 2), (0, 0)), mode="edge")
                path = np.r_[path[:1], sum(q[i:len(path) + i] for i in range(5))[1:-1] / 5, path[-1:]]
            out.append({"victima": tr["nr"], "prioritate": tr.get("prioritate"), "drum": path, "loc": tr["pos"]})
        return sorted(out, key=lambda e: e["prioritate"] != "roșu")

    def parking(self, xy, start) -> np.ndarray:
        """Un loc apropiat unde robotul nu stă în calea salvatorilor (drum către el; gol = rămâne unde e)."""
        def clear_of(p):
            paths = self.rescue_paths(start, p)
            return paths and all(len(e["drum"]) and np.min(np.linalg.norm(e["drum"] - p, axis=1)) > 0.75 for e in paths)

        xy = np.asarray(xy, float)
        if clear_of(xy):
            return np.zeros((0, 2))
        dist, pred, _ = self._costs(xy)
        cells = [c for c in np.argwhere((dist < 9.0) & (self.hits < 0)) if (c % 4 == 0).all()]
        for c in sorted(cells, key=lambda c: dist[tuple(c)])[:40]:
            if clear_of(self.center(c)):
                return self._path(pred, tuple(c), self.cell(xy))
        return np.zeros((0, 2))

    def doorways(self) -> list[dict]:
        """Pereții transversali din hartă și trecerea liberă prin ei: {x, latime}."""
        y = self.y0 + (np.arange(self.shape[1]) + 0.5) * RES
        inner = np.abs(y) < y.max() - 0.3
        occ, out = self.hits > 0, []
        for i in range(5, self.shape[0] - 5):
            if occ[i, inner].mean() < 0.4:
                continue
            free = np.r_[0, (self.hits[i] < 0).astype(int), 0]
            a, b = np.flatnonzero(np.diff(free) == 1), np.flatnonzero(np.diff(free) == -1)
            gap = float((b - a).max() * RES) if len(a) else 0.0
            total = int((self.hits[i] < 0).sum())  # la un perete, tot ce e liber e chiar trecerea; la o mobilă, nu
            if not 0.6 <= gap <= 1.9 or total > gap / RES + 3:
                continue
            x = self.x0 + (i + 0.5) * RES
            if out and x - out[-1]["x"] < 0.6:
                out[-1]["latime"] = min(out[-1]["latime"], round(gap, 1))
            else:
                out.append({"x": x, "latime": round(gap, 1)})
        return out

    def grid(self):
        """Harta pentru raport: (x0, y0, celula, ocupat, liber)."""
        return self.x0, self.y0, RES, (self.hits > 0).tolist(), (self.hits < 0).tolist()

    def _decide(self, tr, xy, yaw, t, hear):
        temp = float(np.median(self.samples)) if self.samples else tr["temp"]
        where = f"({tr['pos'][0]:.1f}, {tr['pos'][1]:.1f})"
        tr["temp"], tr["t_decis"] = temp, t
        if not self.samples:
            tr["state"] = "neatins"
            self.log(f"sursa caldă de la {where} nu se mai vede; o trec în raport ca neverificată")
        elif not HUMAN[0] <= temp <= HUMAN[1]:
            tr["state"], tr["aude"] = "respins", False
            self.log(f"sursa de la {where} are {temp:.0f} °C: nu e om, o resping")
        else:
            heard = hear()
            look = math.atan2(*(tr["pos"] - xy)[::-1])
            tr["state"], tr["aude"] = "victima", bool(heard and abs(wrap(heard[0] - look)) < math.radians(25))
            n = sum(k["state"] == "victima" for k in self.tracks)
            tr["nr"] = n
            self.log(f"VICTIMA {n} la {where}, {temp:.0f} °C, {'răspunde (bate)' if tr['aude'] else 'nu răspunde'}")

    def report(self) -> list[dict]:
        out = []
        for k in self.tracks:
            if k["state"] == "nou" and k["n"] < 2:
                continue
            tr = {q: k[q] for q in ("batai", "respiratie", "miscare_mm", "prioritate", "motiv", "lasat") if q in k}
            out.append({
                "tip": {"victima": f"victima {k.get('nr')}", "respins": "sursă falsă"}.get(k["state"], "neverificată"),
                "x": round(float(k["pos"][0]), 2), "y": round(float(k["pos"][1]), 2), "temperatura": round(k["temp"], 1),
                "raspunde": bool(k.get("raspunde", k.get("aude", False))),
                "t": round(float(k.get("t_decis", k["t"])), 1), **tr})
        return out
