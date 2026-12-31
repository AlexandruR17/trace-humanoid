"""Ajutorul dat victimei: se apropie, vorbește, ascultă răspunsul, măsoară respirația, dă prioritatea, lasă pachetul.

Ca și `search.py`, fără Isaac. Corpul (vocea, sunetele, zăvorul pachetului, înălțimea bazinului) e în spatele unui
obiect `body`, scris de `scripts/trace_mission.py`; testele folosesc unul fals.

    body.say(replica) -> durata [s]        body.sound(nume, (x, y))        body.breath(ritm, durata, (x, y))
    body.release(ce, (x, y), direcție)     body.height = înălțimea cerută a bazinului [m] sau None
"""
from __future__ import annotations

import math

import numpy as np

from sar.perception.acoustic import count_knocks
from sar.perception.breathing import analyse, triage

NEAR = 0.95  # [m] distanța dorită până la mijlocul victimei
APPROACH_MAX, TURN_MAX = 20.0, 12.0  # [s] apoi continuă de unde este
REPLY_TIME = 3.0  # [s] cât ascultă după o întrebare
QUIET_TIME = 1.0  # [s] stă nemișcat înainte de măsurătoare
BREATH_TIME, BREATH_DT = 16.0, 0.1  # [s] fereastra de măsurare și pasul ei
CROUCH, CROUCH_TIME, RISE_TIME = 0.50, 2.2, 1.6  # [m], [s], [s] la lăsarea pachetului


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Care:
    def __init__(self, brain, track: dict, sensors, body, t: float):
        self.b, self.tr, self.sensors, self.body = brain, track, sensors, body
        self.steps = ["APROPIERE", "SPRE_VICTIMA", "INTREABA", "ASCULTA", "LINISTE", "RESPIRATIE", "PRIORITATE",
                      "INTOARCE", "COBOARA", "LASA", "URCA"]
        self.k, self.t0, self.t_start, self.wait = 0, t, t, 0.0
        self.tries, self.path, self.t_plan = 0, np.zeros((0, 2)), -9.0
        self.samples: list[tuple[float, float, float]] = []
        self.lidar0, self.busy = None, 0.0
        self.item = None

    @property
    def phase(self) -> str:
        return self.steps[self.k] if self.k < len(self.steps) else "GATA"

    def _next(self, t: float, step: str | None = None):
        self.k = self.steps.index(step) if step else self.k + 1
        self.t0, self.wait = t, 0.0

    def _turn(self, target: float, yaw: float, dt: float) -> float | None:
        err = _wrap(target - yaw)
        if abs(err) < 0.2 or dt > TURN_MAX:
            return None
        return float(np.clip(1.5 * err, -0.6, 0.6) if abs(err) > 0.35 else math.copysign(0.4, err))

    def step(self, pose, t: float) -> tuple[float, float]:
        x, y, yaw = pose
        xy, dt, tr, log = np.array([x, y]), t - self.t0, self.tr, self.b.log
        to_victim = math.atan2(*(tr["pos"] - xy)[::-1])
        p = self.phase
        if p == "APROPIERE":
            if t - self.t_plan > 1.0:
                self.t_plan = t
                self.path = self._route(xy)
            if dt > APPROACH_MAX or not len(self.path) or np.linalg.norm(self.path[-1] - xy) < 0.15:
                self.path = np.zeros((0, 2))
                self._next(t)
                return 0.0, 0.0
            self.b.path = self.path
            vx, wz = self.b._follow(xy, yaw)  # noqa: SLF001
            return min(vx, 0.3), wz
        if p == "SPRE_VICTIMA":
            wz = self._turn(to_victim, yaw, dt)
            if wz is None:
                self._next(t)
                return 0.0, 0.0
            return 0.0, wz
        if p == "INTREABA":
            if self.wait == 0.0:
                self.tries += 1
                log("întreb victima dacă mă aude" if self.tries == 1 else "nu a răspuns; întreb din nou")
                self.wait = self.body.say("r_salut" if self.tries == 1 else "r_asculta")
            elif dt >= self.wait:
                self._next(t)
            return 0.0, 0.0
        if p == "ASCULTA":
            if self.wait == 0.0:
                self.wait = REPLY_TIME
                self.answer = self.sensors.reply((x, y, 1.1), yaw, self.body, REPLY_TIME)
            elif dt >= self.wait:
                n = count_knocks(*self.answer)
                tr["batai"], tr["raspunde"] = n, n >= 2
                if n >= 2:
                    log(f"aud {n} bătăi: e conștientă; vocea ei ajunge la salvatori prin radio")
                    busy = self.sensors.speak(self.body) + self.body.say("r_auzit")
                    self._next(t)
                    self.busy = busy
                elif self.tries < 2:
                    self._next(t, "INTREABA")
                else:
                    log("nu răspunde la două încercări")
                    self._next(t)
            return 0.0, 0.0
        if p == "LINISTE":
            if self.wait == 0.0:
                if dt < self.busy:  # întâi se termină replicile
                    return 0.0, 0.0
                log(f"măsor respirația din mișcarea pieptului ({BREATH_TIME:.0f} s, nemișcat)")
                self.wait = dt + max(QUIET_TIME, self.body.say("r_masor") if tr["raspunde"] else 0.0)
            elif dt >= self.wait:
                self.samples, self.lidar0 = [], self._ceiling(x, y)
                self.sensors.breath_sound(self.body, tr["pos"], BREATH_TIME)
                self._next(t)
            return 0.0, 0.0
        if p == "RESPIRATIE":
            if dt >= len(self.samples) * BREATH_DT:
                s = self.sensors.chest((x, y, 1.1), tr["pos"], t)
                self.samples.append((dt, *(s if s else (0.0, 0.0))))
            if dt >= BREATH_TIME:
                self._next(t)
            return 0.0, 0.0
        if p == "PRIORITATE":
            if self.wait == 0.0:
                b = analyse(*np.array(self.samples).T)
                color, why = triage(tr["raspunde"], b)
                tr["respiratie"] = round(b.rate) if b.found else None
                tr["miscare_mm"] = round(b.amplitude * 1000, 1) if b.found else None
                tr["prioritate"], tr["motiv"] = color, why
                drift = np.median(np.abs(self._ceiling(x, y) - self.lidar0))
                self.b.stability.append({"x": x, "y": y, "durata": BREATH_TIME, "deplasare_mm": round(1000 * float(drift), 1)})
                log("respirație: " + (f"{b.rate:.0f}/min, pieptul se mișcă {b.amplitude * 1000:.0f} mm" if b.found
                                      else "nu o pot confirma"))
                log(f"PRIORITATE {color.upper()}: {why}")
                self.item = "pachet" if tr["raspunde"] else "lumina"
                said = "r_pachet" if tr["raspunde"] else "r_nuraspunde" if b.found else "r_neclar"
                self.wait = self.body.say(said)
                if not tr["raspunde"]:
                    self.wait += self.body.say("r_lumina")
            else:  # vorbește în timp ce se întoarce
                self._next(t)
            return 0.0, 0.0
        if p == "INTOARCE":  # pachetul e pe spate: se întoarce cu spatele la victimă
            wz = self._turn(to_victim + math.pi, yaw, dt)
            if wz is None:
                self._next(t)
                return 0.0, 0.0
            return 0.0, wz
        if p == "COBOARA":
            self.body.height = CROUCH
            if dt > CROUCH_TIME:
                self._next(t)
            return 0.0, 0.0
        if p == "LASA":
            tr["lasat"] = "pachet de ajutor" if self.item == "pachet" else "lumină de semnalizare"
            self.body.release(self.item, (x, y), yaw)
            log(f"am lăsat lângă victimă: {tr['lasat']}")
            self._next(t)
            return 0.0, 0.0
        if p == "URCA":
            self.body.height = None
            if dt > RISE_TIME:
                self._next(t)
            return 0.0, 0.0
        return 0.0, 0.0

    def _ceiling(self, x, y) -> np.ndarray:
        return np.mean([self.sensors.overhead((x, y, 1.1)) for _ in range(12)], 0)  # media scade zgomotul la ~3 mm

    def _route(self, xy) -> np.ndarray:
        """Drumul până la cel mai bun loc de lângă victimă (la ~0.95 m de mijlocul ei, în afara obstacolelor)."""
        b = self.b
        dist, pred, _ = b._costs(xy)  # noqa: SLF001
        ii, jj = np.indices(b.shape)
        r = np.hypot(b.x0 + (ii + 0.5) * 0.1 - self.tr["pos"][0], b.y0 + (jj + 0.5) * 0.1 - self.tr["pos"][1])
        score = np.where((r < 1.6) & (r > 0.6) & (b.hits < 0), dist + 6.0 * np.abs(r - NEAR), np.inf)
        k = np.unravel_index(np.argmin(score), b.shape)
        if not np.isfinite(score[k]):
            return np.zeros((0, 2))
        path = b._path(pred, k, b.cell(xy))  # noqa: SLF001
        return path if len(path) else np.array([xy])
