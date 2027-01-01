"""Senzorii și mecatronica de la bord, legate la robotul din simulare.

Citește din fizică forțele de contact, cuplurile, vitezele articulațiilor și mișcarea corpului, și le dă modelelor din
`sar/mechatronics`. Ce află robotul îi schimbă mersul: încetinește când alunecă, când un motor se încălzește sau când praful
îi orbește camera. Drumul misiunii folosește în continuare poziția din simulare; localizarea proprie e doar comparată cu ea.
"""
from __future__ import annotations

import base64
import math

import numpy as np

from sar.mechatronics.foot_force import CELLS, HALF, X0, X1, Foot
from sar.mechatronics.joint_health import WARM, JointHealth, readable
from sar.mechatronics.range_fusion import CLEAR_AIR, RangeFusion
from sar.mechatronics.state_estimator import Localization
from sar.mechatronics.vibration import LEAD, SlabMonitor

TOUCH = 40.0  # [N] de aici un corp al robotului stă pe sol
ECHO_DT, CONE = 0.1, math.radians(12)  # [s] între două ecouri; jumătatea conului
SLIP_HOLD, SLIP_FACTOR, DUST_FACTOR = 1.5, 0.7, 0.5  # [s] cât merge mai încet după o alunecare și cu cât
DUST, DUST_TAU, DUST_RISE = 1.3, 4.0, 1.0  # [1/m] praful ridicat de replică; [s] în cât se așază și în cât se ridică
NEWS_GAP = 12.0  # [s] între două anunțuri de același fel
COLUMNS = ("t", "baterie", "putere", "motor", "er_fuziune", "er_encodere", "ultrasunete", "camera", "fuziune", "vizibil", "gaz", "gaz_necalibrat",
           "co", "radiatii", "talpa_st", "talpa_dr", "ruliu", "tangaj", "viteza", "raport", "frecare", "semnal")


class Onboard:
    def __init__(self, env, sensors, detector, pose, air: float):
        self.env, self.sensors, self.detector, self.air = env, sensors, detector, air
        self.robot, self.contact = env.scene["robot"], env.scene["contact_forces"]
        bodies, touch = list(self.robot.body_names), list(self.contact.body_names)
        self.touch = [bodies.index(n) for n in touch]  # corpul robotului pentru fiecare senzor de contact
        joints = list(self.robot.joint_names)
        self.feet = []
        for side in ("left", "right"):
            pitch, roll = joints.index(f"{side}_ankle_pitch_joint"), joints.index(f"{side}_ankle_roll_joint")
            self.feet.append((Foot(len(self.feet)), touch.index(f"{side}_ankle_roll_link"), pitch, roll))
        self.joints = JointHealth(joints, ambient=air)
        self.where = Localization(*pose)
        self.range = RangeFusion()
        self.slab: SlabMonitor | None = None
        self.node = None  # unde e lăsat accelerometrul
        self.t, self.velocity, self.t_echo, self.slip_until, self.dust_from = 0.0, None, -9.0, -9.0, None
        self.slips, self.lead, self.quake_from, self.strong_until = 0, None, None, -9.0
        self.tilt, self.speed, self.acc = (0.0, 0.0), 0.0, 9.81
        self.news: list[tuple[str, str]] = []
        self.said: dict[str, float] = {}
        self.factor, self.energy, self.worst_error, self.hot = 1.0, 0.0, 0.0, 0.0
        self.extinction = CLEAR_AIR
        self.signal = None  # [dBm] legătura radio, pusă de misiune
        self.ground = np.zeros(3)  # [m/s²] accelerația podelei, cât ține replica
        self.yaw = float(pose[2])

    # --- din misiune
    def _tell(self, key: str, text: str, sound: str = ""):
        if self.t - self.said.get(key, -99.0) > NEWS_GAP:
            self.said[key] = self.t
            self.news.append((text, sound))

    def place_node(self, xyz):
        """Pachetul lăsat lângă victimă are în el un accelerometru: de acum ascultă placa."""
        if self.slab is None:
            self.slab, self.node = SlabMonitor(), tuple(xyz)
            self._tell("nod", "accelerometrul din pachet ascultă placa")

    def quake(self) -> float:
        """Începe o replică: întoarce peste cât timp vine zguduitura puternică [s]."""
        if self.slab is None:
            return 0.0
        self.quake_from, self.lead = self.t, None
        self.slab.before = self.slab.before or self.slab.frequency()  # cât semnalul e încă doar vibrația clădirii
        return LEAD

    def shaken(self, seconds: float):
        """A venit zguduitura: se ridică praf."""
        self.dust_from, self.strong_until = self.t, self.t + seconds

    def dusty(self, frame: dict, far: float) -> dict:
        """Cadrul de adâncime, fără pixelii acoperiți de praf."""
        k = self.extinction - CLEAR_AIR
        if k < 0.02:
            return frame
        r = frame["range"]
        lost = self.range.rng.random(r.shape) > np.exp(-2 * k * r)
        return {**frame, "range": np.where(lost, far, r)}

    # --- un pas
    def step(self, dt: float, pose, head, strength: float, inside: bool):
        import torch  # noqa: PLC0415

        self.t += dt
        d, n = self.robot.data, len(self.robot.joint_names)
        v = torch.cat([d.applied_torque.torch[0], d.joint_vel.torch[0], d.root_lin_vel_w.torch[0], d.root_ang_vel_w.torch[0],
                       d.projected_gravity_b.torch[0], self.contact.data.net_forces_w.torch[0].reshape(-1),
                       d.body_lin_vel_w.torch[0].reshape(-1)]).cpu().numpy().astype(float)
        torque, rates, lin, g = v[:n], v[n:2 * n], v[2 * n:2 * n + 3], v[2 * n + 6:2 * n + 9]
        k = 2 * n + 9 + 3 * len(self.touch)
        force, body = v[2 * n + 9:k].reshape(-1, 3), v[k:].reshape(-1, 3)
        self.speed = float(np.hypot(*lin[:2]))
        self.tilt = (math.degrees(math.atan2(-g[1], -g[2])), math.degrees(math.atan2(g[0], math.hypot(g[1], g[2]))))
        # tălpile
        for foot, i, pitch, roll in self.feet:
            if foot.step(force[i], torque[pitch], torque[roll], float(np.hypot(*body[self.touch[i], :2])), dt):
                self.slips += 1
                if self.t - self.said.get("alunecare", -99.0) > NEWS_GAP:  # multe alunecări mici nu țin robotul încet tot drumul
                    self.slip_until = self.t + SLIP_HOLD
                self._tell("alunecare", "talpa alunecă: merg mai încet", "r_aluneca")
        # localizarea: corpul cel mai încărcat stă pe sol
        i = int(np.argmax(force[:, 2]))
        encoder = (lin - body[self.touch[i]])[:2] if force[i, 2] > TOUCH else None
        acc = np.zeros(3) if self.velocity is None else (lin - self.velocity) / dt
        acc = acc + self.ground  # IMU-ul simte și podeaua care se mișcă cu robotul pe ea
        self.velocity, self.acc = lin, float(np.linalg.norm(acc + (0, 0, 9.81)))
        rate, self.yaw = ((pose[2] - self.yaw + math.pi) % (2 * math.pi) - math.pi) / dt, pose[2]
        self.where.step(dt, pose[:2], pose[2], acc[:2], rate, encoder)
        self.worst_error = max(self.worst_error, self.where.errors()["fuziune"])
        # motoarele și bateria
        heat = self.joints.step(torque, rates, dt)
        self.energy = self.joints.battery.energy_used_wh
        top = self.joints.hottest
        self.hot = max(self.hot, float(self.joints.thermal.t_w[top]))
        if self.joints.thermal.t_w[top] > WARM:
            self._tell("cald", f"motor cald: {readable(self.joints.names[top]).lower()}, {self.joints.thermal.t_w[top]:.0f} °C", "r_cald")
        # praful și distanța din față
        dust = 0.0 if self.dust_from is None or not inside else DUST * min((self.t - self.dust_from) / DUST_RISE, 1.0) * math.exp(-max(self.t - self.dust_from - 2.0, 0.0) / DUST_TAU)
        self.extinction = CLEAR_AIR + dust
        if self.t - self.t_echo >= ECHO_DT - 1e-6:
            self.t_echo = self.t
            was = self.range.blind
            self.range.step(self._ahead(head, pose[2]), self.air, self.extinction)
            if self.range.blind and not was and dust > 0.5:
                self._tell("praf", "praf dens: camera nu mai vede, trec pe ultrasunete", "r_praf")
            elif was and not self.range.blind and "praf" in self.said:
                self._tell("senin", "praful s-a așezat: camera vede din nou")
        # accelerometrul de pe placă
        if self.slab is not None:
            early = self.quake_from is not None and self.t < self.quake_from + LEAD
            if self.slab.step(dt, strength, early):
                self.lead = self.quake_from + LEAD - self.t if early else None
                if early:
                    self._tell("vibratii", f"accelerometrul simte o undă slabă: mă opresc cu {self.lead:.1f} s înainte de zguduitură", "r_vibratii")
            if self.strong_until > 0 and self.t > self.strong_until:
                self.strong_until = -9.0
                self.slab.damaged()
            if self.slab.hit and self.slab.before and self.slab.after is None and int(self.t / dt) % 25 == 0:
                self.slab.after = self.slab.frequency()
                if self.slab.after:
                    self._tell("frecventa", f"frecvența clădirii: {self.slab.before:.1f} Hz înainte de replică, {self.slab.after:.1f} Hz după")
        self.factor = heat * (SLIP_FACTOR if self.t < self.slip_until else 1.0) * (DUST_FACTOR if self.range.blind else 1.0)

    @property
    def warned(self) -> bool:
        """Accelerometrul a simțit unda slabă, iar zguduitura nu a venit încă."""
        return self.lead is not None and self.t < self.quake_from + LEAD + 0.1

    def _ahead(self, head, yaw: float) -> float:
        """Primul obiect din conul senzorilor [m]; podeaua reflectă ecoul în altă parte, deci nu contează."""
        a = np.linspace(0, 2 * math.pi, 7)[:-1]
        side, up = np.r_[0, np.cos(a)] * math.tan(CONE), np.r_[0, np.sin(a)] * math.tan(CONE)
        c, s = math.cos(yaw), math.sin(yaw)
        d = np.c_[c - s * side, s + c * side, up]
        r, idx = self.sensors._cast(np.array([head[0], head[1], max(head[2] - 0.25, 0.2)]), d / np.linalg.norm(d, axis=1, keepdims=True), 9.0)  # noqa: SLF001
        return float(np.where(idx >= 0, r, 9.0).min())

    # --- pentru pagina web și raport
    def row(self) -> list:
        """O linie din istoric (vezi COLUMNS)."""
        e, j, r, gas = self.where.errors(), self.joints, self.range, self.detector.gas
        num = (self.t, j.battery.soc * 100, j.power, j.thermal.t_w[j.hottest], e["fuziune"], e["encodere"], r.ultrasonic, r.camera, r.fused,
               r.valid * 100, gas.lie, gas.lie_raw, self.detector.value[1], self.detector.value[2], self.feet[0][0].load, self.feet[1][0].load,
               *self.tilt, self.speed, self.slab.ratio if self.slab else None, max(f[0].grip for f in self.feet), self.signal)
        return [None if q is None else round(float(q), 3) for q in num]

    def state(self, t: float) -> dict:
        j, gas, e = self.joints, self.detector.gas, self.where.errors()
        average = self.energy * 3600 / max(self.t, 1.0) if self.t > 20 else j.power
        out = {
            "baterie": {"procent": j.battery.soc * 100, "tensiune": j.battery.terminal_voltage(), "putere": j.power,
                        "curent": j.power / j.battery.terminal_voltage(), "minute": j.minutes_left(average), "consum": self.energy},
            "motoare": [{"cheie": n, "nume": readable(n), "t": float(j.thermal.t_w[i]), "cuplu": float(j.tau[i]), "curent": float(j.thermal.current[i]),
                         "plin": float(abs(j.tau[i]) / j.thermal.peak[i])} for i, n in enumerate(j.names)],
            "talpi": [{"celule": f[0].cells.tolist(), "cop": f[0].cop, "total": f[0].load, "aluneca": f[0].slipping} for f in self.feet],
            "talpa": {"x0": X0, "x1": X1, "y": HALF, "nume": CELLS},
            "atitudine": {"ruliu": self.tilt[0], "tangaj": self.tilt[1], "acc": self.acc},
            "loc": {"erori": e, "sigma": self.where.sigma, "drum": self.where.path, "x": self.where.s[0], "y": self.where.s[1]},
            "distanta": {"ecou": self.range.echo_us, "ultrasunete": self.range.ultrasonic, "camera": self.range.camera, "fuziune": self.range.fused,
                         "vizibil": self.range.valid * 100, "pondere": self.range.weight * 100},
            "gaz": {"ppm": gas.ppm, "rs": gas.rs, "v": gas.v_sensor, "adc": gas.v_adc, "cod": gas.code, "brut": gas.lie_raw, "lie": gas.lie},
            "alunecari": self.slips, "viteza": self.factor, "placa": None,
        }
        if self.slab is not None:
            f, a = self.slab.spectrum()
            out["placa"] = {"unda": np.round(self.slab.data[-600:], 1).tolist(), "f": np.round(f[::6], 2).tolist(), "a": np.round(a[::6], 3).tolist(),
                            "raport": self.slab.ratio, "inainte": self.slab.before or self.slab.frequency(), "dupa": self.slab.after,
                            "avans": self.lead, "x": self.node[0], "y": self.node[1]}
        return out

    def result(self) -> dict:
        """Rezumatul echipamentului pentru raport."""
        e, j = self.where.errors(), self.joints
        return {"baterie": j.battery.soc * 100, "consum": self.energy, "motor": readable(j.names[j.hottest]), "motor_max": self.hot,
                "drum": self.where.path, "erori": e, "alunecari": self.slips, "avans": self.lead,
                "inainte": self.slab.before if self.slab else None, "dupa": self.slab.after if self.slab else None}


def pictures(frame: dict, far: float) -> dict:
    """Imaginile termică și de adâncime, pe 8 biți, pentru pagina web."""
    r = frame["range"]
    near = np.where(r < far - 0.1, np.clip(255 * (1 - r / far), 1, 255), 0).astype(np.uint8)
    h, w = r.shape
    hot = frame["temps"]
    return {"w": w, "h": h, "termic": base64.b64encode(np.ascontiguousarray(frame["img"], np.uint8)).decode(),
            "adancime": base64.b64encode(near).decode(), "cald": float(np.max(hot)), "rece": float(np.min(hot)), "departe": far}
