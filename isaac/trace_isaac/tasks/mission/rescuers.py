"""Salvatorii intră după ce au primit raportul robotului: sprijină plăcile, apoi merg pe drumul trimis de el.

Doar vizual, fără coliziuni. Mișcarea lor e desenată pe cadre (mers, coate și genunchi, târâre, îngenuncheat), alese
după distanța parcursă, ca tălpile să nu alunece; în camere merg pe drumurile planificate pe harta robotului.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import people

ROOT = "/World/TraceVisual/salvatori"
KNEES_X, LOW_X, UP_X = -11.1, -5.7, 0.55  # [m] bazinul salvatorului: de aici în genunchi, de aici târâș, de aici în picioare
SPEED = {"mers": 2.0, "genunchi": 1.1, "taras": 0.85}  # [m/s]
CYCLE = {"mers": 1.45, "genunchi": 0.85, "taras": 0.75}  # [m] parcurși într-un ciclu
N = 8  # cadre pe ciclu
CHANGE = {("mers", "genunchi"): 4, ("genunchi", "taras"): 3, ("taras", "genunchi"): 3, ("genunchi", "mers"): 5, ("mers", "ingenuncheat"): 4}
CHANGE_DT = 0.09  # [s] un cadru de trecere
PROP_TIME = 2.0  # [s] montarea popilor
START = people.WAITING
AID, AID_DT = 6, 0.16  # cadrele mâinilor în timpul primului ajutor; [s] un cadru


# ---------------------------------------------------------------------------------------------- posturile
HIP, FWD = 98, 0.16  # coate și genunchi: înclinarea bazinului [grade] și cât de în față stau mâinile


def _align(a, b) -> np.ndarray:
    """Rotația cea mai scurtă care duce direcția `a` în `b`."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        return people.euler((0, 0, 180))
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _arm(side: str, upper, fore, hand=None) -> dict:
    """Brațul din direcțiile dorite, în axele trunchiului (x = stânga, −y = în față, z = spre cap)."""
    x = np.array([1.0 if side == "L" else -1.0, 0, 0])
    r1 = _align(x, upper)
    r2 = _align(x, r1.T @ np.asarray(fore, float))
    out = {f"{side}_Upperarm": r1, f"{side}_Forearm": r2}
    if hand is not None:
        out[f"{side}_Hand"] = _align(x, (r1 @ r2).T @ np.asarray(hand, float))
    return out


def pose(mode: str, phase: float = 0.0) -> dict:
    """Postura la faza `phase` (0…1) a ciclului."""
    s, c = math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)
    if mode == "mers":
        out = {"Hip": (4, 0, 0)}
        for side, k, kc in (("L", s, c), ("R", -s, -c)):
            out[f"{side}_Thigh"] = (-6 - 24 * k, 0, 0)  # în față când k > 0
            out[f"{side}_Calf"] = (8 + 48 * max(0.0, kc) ** 1.5, 0, 0)  # piciorul care vine în față e îndoit
            out[f"{side}_Foot"] = (8 * k, 0, 0)
            lat = 0.22 if side == "L" else -0.22
            swing = -0.42 * k  # brațul merge invers față de piciorul de pe aceeași parte
            out |= _arm(side, (lat, -swing, -1), (lat * 0.6, -swing - 0.35, -1))
        return out
    if mode == "genunchi":
        out = {"Hip": (HIP, 0, 0), "Head": (-52, 0, 0)}
        for side, k in (("L", s), ("R", -s)):
            out[f"{side}_Thigh"] = (-HIP - 15 * k, 0, 0)
            out[f"{side}_Calf"] = (92 + 10 * k, 0, 0)
            out[f"{side}_Foot"] = (38, 0, 0)
            lat = 0.10 if side == "L" else -0.10
            fwd = FWD - 0.24 * k  # mâna opusă genunchiului care înaintează
            out |= _arm(side, (lat, -1, fwd), (0, -1, fwd + 0.1), (0, -0.25, 1))
        return out
    if mode == "taras":
        out = {"Hip": (88, 0, 5 * s), "Head": (-42, 0, 0)}
        for side, k in (("L", s), ("R", -s)):
            lat, up = (1.0 if side == "L" else -1.0), 0.5 + 0.5 * k
            out[f"{side}_Thigh"] = people.euler((0, -lat * (10 + 48 * up), 0))  # genunchiul trage în lateral
            out[f"{side}_Calf"] = people.euler((0, lat * 62 * up, 0))
            out[f"{side}_Foot"] = (55, 0, 0)
            out |= _arm(side, (0.75 * lat, -0.35, 0.75 - 0.3 * up), (-0.45 * lat, -0.12, 0.9), (0, 0, 1))
        return out
    if mode == "ajutor":  # în genunchi, aplecat, cu mâinile lucrând deasupra victimei
        out = pose("ingenuncheat") | {"Hip": (30, 0, 0), "Head": (14, 0, 0), "L_Thigh": (-116, 0, -8), "R_Thigh": (-28, 0, 8)}
        out |= _arm("L", (0.15, -0.9, -0.55 + 0.12 * s), (-0.20, -1, -0.15 + 0.25 * s))
        return out | _arm("R", (-0.15, -0.9, -0.55 - 0.12 * s), (0.20, -1, -0.15 - 0.25 * s))
    if mode == "ingenuncheat":
        out = {"Hip": (14, 0, 0), "Head": (22, 0, 0), "L_Thigh": (-100, 0, -8), "L_Calf": (92, 0, 0), "L_Foot": (-4, 0, 0),
               "R_Thigh": (-12, 0, 8), "R_Calf": (96, 0, 0), "R_Foot": (45, 0, 0)}
        out |= _arm("L", (0.25, -0.75, -0.8), (-0.15, -1, -0.55))
        return out | _arm("R", (-0.2, -0.65, -0.85), (0.1, -1, -0.7))
    raise ValueError(mode)


def _matrix(v) -> np.ndarray:
    return v if isinstance(v, np.ndarray) else people.euler(v)


def between(a: dict, b: dict, u: float) -> dict:
    """Postura intermediară: fiecare articulație se rotește pe drumul cel mai scurt."""
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    out = {}
    for k in a.keys() | b.keys():
        ra, rb = (_matrix(p.get(k, (0, 0, 0))) for p in (a, b))
        step = Rotation.from_matrix(ra.T @ rb).as_rotvec()
        out[k] = ra @ Rotation.from_rotvec(u * step).as_matrix()
    return out


def frames() -> dict[str, dict]:
    """Toate cadrele: nume -> postură."""
    out = {f"{m}_{i}": pose(m, i / N) for m in ("mers", "genunchi", "taras") for i in range(N)}
    for (a, b), n in CHANGE.items():
        for i in range(n):
            out[f"{a}_{b}_{i}"] = between(pose(a), pose(b), (i + 1) / (n + 1))
    out["ingenuncheat_0"] = pose("ingenuncheat")
    out |= {f"ajutor_{i}": pose("ajutor", i / AID) for i in range(AID)}
    return out


# ---------------------------------------------------------------------------------------------- mișcarea
class Walker:
    """Un salvator pe un drum dat: poziție, direcție și cadrul de arătat, la fiecare moment."""

    def __init__(self, route: np.ndarray, look_at, delay: float):
        self.p = np.asarray(route, float)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        self.look, self.delay = np.asarray(look_at, float), delay
        self.d, self.mode, self.t_change, self.next = 0.0, "mers", 0.0, None
        self.xy, self.yaw, self.done = self.p[0], None, False
        self.helping, self.t_help = False, 0.0  # lucrează cu mâinile (prim ajutor)

    def _at(self, d):
        return np.array([np.interp(d, self.s, self.p[:, i]) for i in (0, 1)])

    def step(self, dt: float) -> str:
        if self.delay > 0:
            self.delay -= dt
        elif self.next is not None:
            self.t_change += dt
            if self.t_change >= CHANGE[self.mode, self.next] * CHANGE_DT:
                self.mode, self.next = self.next, None
                self.done = self.mode == "ingenuncheat"
        elif not self.done:
            want = "genunchi" if KNEES_X < self.xy[0] < LOW_X else "taras" if LOW_X <= self.xy[0] < UP_X else "mers"
            if self.d >= self.s[-1] - 1e-6:
                want = "ingenuncheat"
            if self.mode == "taras" and want == "mers":  # se ridică prin genunchi
                want = "genunchi"
            if want != self.mode:
                self.next, self.t_change = want, 0.0
            else:
                self.d = min(self.d + SPEED[self.mode] * dt, self.s[-1])
                self.xy = self._at(self.d)
        ahead = self.look - self.xy if self.done or self.next == "ingenuncheat" else self._at(self.d + 0.35) - self._at(self.d - 0.1)
        if np.linalg.norm(ahead) > 1e-3:
            want = math.atan2(ahead[1], ahead[0])
            err = 0.0 if self.yaw is None else (want - self.yaw + math.pi) % (2 * math.pi) - math.pi
            self.yaw = want if self.yaw is None else self.yaw + float(np.clip(err, -2.5 * dt, 2.5 * dt))
        if self.next is not None:
            return f"{self.mode}_{self.next}_{min(int(self.t_change / CHANGE_DT), CHANGE[self.mode, self.next] - 1)}"
        if self.done and self.helping:
            self.t_help += dt
            return f"ajutor_{int(self.t_help / AID_DT) % AID}"
        if self.done:
            return "ingenuncheat_0"
        return f"{self.mode}_{int(self.d / CYCLE[self.mode] * N) % N}"


def route(start, inside: np.ndarray) -> np.ndarray:
    """Din curte, pe axa intrării, apoi pe drumul din camere."""
    pts = [start, (-13.0, 0.0), (UP_X + 0.1, 0.0)]
    inside = np.asarray(inside, float).reshape(-1, 2)
    inside = inside[np.cumsum(inside[:, 0] > UP_X + 0.4) > 0]
    return np.vstack([pts, inside])


# ---------------------------------------------------------------------------------------------- scena
class Rescuers:
    def __init__(self, stage, root: str, local=None, preview: bool = False):
        """Scrie cadrele ascunse (la început, ca materialele să fie gata când intră)."""
        from pxr import Gf, UsdGeom  # noqa: PLC0415

        from .visuals import make_material, texture_path, write_mesh  # noqa: PLC0415

        self._Gf, self._UG, self.stage = Gf, UsdGeom, stage
        src = f"{root}/{people.RESCUER}"
        path = local(src) if local else src
        folder = os.path.dirname(people.RESCUER)
        UsdGeom.Xform.Define(stage, ROOT)
        mats = {}
        first = f"{ROOT}/om_0"
        self.op = [UsdGeom.Xform.Define(stage, first).AddTransformOp()]
        self.names = list(frames())
        for name, p in frames().items():
            meshes = people.posed_person(path, p)
            low = min(m["points"][:, 2].min() for m in meshes)
            UsdGeom.Xform.Define(stage, f"{first}/{name}").MakeInvisible()
            for m in meshes:
                if m["name"] not in mats:
                    tex = {k: v if texture_path("", v) == v.replace("\\", "/") else f"{folder}/{v}" for k, v in m["tex"].items()}
                    mats[m["name"]] = make_material(stage, f"{ROOT}/Looks/{m['name']}", {"tex": tex, "tint": m["tint"]},
                                                    root, preview, local)
                write_mesh(stage, f"{first}/{name}/{m['name']}", m["points"] - (0, 0, low), m["counts"], m["indices"],
                           m["st"], mats[m["name"]], smooth=True)
        second = stage.DefinePrim(f"{ROOT}/om_1", "Xform")
        second.GetReferences().AddInternalReference(first)
        self.op.append(UsdGeom.Xformable(second).GetOrderedXformOps()[0])
        for name in self.names:  # valoare proprie: altfel al doilea ar arăta și cadrul primului
            UsdGeom.Imageable(stage.GetPrimAtPath(f"{ROOT}/om_1/{name}")).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        self.shown: list[str | None] = [None, None]
        self.men: list[Walker] = []
        self.t = 0.0
        self.aid = None
        try:
            from .first_aid import FirstAid  # noqa: PLC0415

            self.aid = FirstAid(stage, root, preview)
        except Exception as e:  # noqa: BLE001
            print(f"[TRACE] primul ajutor nu s-a putut pregăti ({type(e).__name__}: {e}); salvatorii doar ajung la victime")
        self.news: list[tuple[str, int]] = []  # ("ajuns" | "preluat", numărul salvatorului), citite de misiune
        self._props(make_material(stage, f"{ROOT}/Looks/pop", dict(color=(0.75, 0.12, 0.03), rough=0.5, metal=0.4), root, preview),
                    make_material(stage, f"{ROOT}/Looks/lemn_pop", dict(color=(0.55, 0.40, 0.24), rough=0.8), root, preview))

    def _props(self, steel, wood):
        """Popi metalici telescopici, cu grindă de lemn sub placă, pe marginile drumului."""
        import trimesh  # noqa: PLC0415

        from .visuals import write_trimesh  # noqa: PLC0415

        a, b = [], []
        for xs, h in (((-9.7, -7.8, -5.9), 1.15), ((-4.2, -2.6, -0.9), 0.75)):
            for x in xs:
                for y in (-1.22, 1.22):
                    for r, z0, z1 in ((0.030, 0.0, 0.6 * h), (0.022, 0.6 * h, h - 0.06), (0.05, 0.6 * h - 0.02, 0.6 * h + 0.02)):
                        a.append(trimesh.creation.cylinder(r, z1 - z0, sections=14).apply_translation((x, y, (z0 + z1) / 2)))
                    a.append(trimesh.creation.box((0.14, 0.14, 0.01)).apply_translation((x, y, 0.005)))
                    b.append(trimesh.creation.box((0.12, 0.40, 0.055)).apply_translation((x, y, h - 0.03)))
        xf = self._UG.Xform.Define(self.stage, f"{ROOT}/popi")
        write_trimesh(self.stage, f"{ROOT}/popi/metal", trimesh.util.concatenate(a), steel)
        write_trimesh(self.stage, f"{ROOT}/popi/lemn", trimesh.util.concatenate(b), wood)
        xf.MakeInvisible()

    def start(self, exits: list[dict]):
        """`exits`: din `SearchBrain.rescue_paths`, în ordinea priorității. Salvatorii care așteptau în curte pornesc."""
        for i in range(2):
            p = self.stage.GetPrimAtPath(f"/World/TraceDecor/salvator_{i}")
            if p:
                self._UG.Xform.Define(self.stage, p.GetPath()).MakeInvisible()  # fără tip, ascunderea n-are efect
        ready = [e for e in exits if len(e["drum"])]
        self.men = []
        gap = (UP_X - LOW_X) / SPEED["taras"] + 2.0  # un singur om odată sub placa cea mai joasă
        for i, e in enumerate(ready[:2]):
            man = Walker(route(START[i], e["drum"]), e["loc"], PROP_TIME + i * gap)
            man.exit = e
            if self.aid is not None:
                man.patient = self.aid.nearest(e["loc"])
                man.look = self.aid.people[man.patient]["xy"] - (0.25, 0.0)  # spre piept
                self.aid.prepare(man.patient, man.p[-1])
            self.men.append(man)
        self.t = 0.0

    @property
    def done(self) -> bool:
        """Toți au ajuns și, dacă se poate, toate victimele sunt preluate."""
        return bool(self.men) and all(m.done for m in self.men) and (
            self.aid is None or all(self.aid.people[m.patient]["done"] for m in self.men))

    def update(self, dt: float):
        if not self.men:
            return
        self.t += dt
        if self.t - dt < PROP_TIME <= self.t:
            self._UG.Imageable(self.stage.GetPrimAtPath(f"{ROOT}/popi")).MakeVisible()
        for k in self.aid.update(dt) if self.aid is not None else ():
            i = next(i for i, m in enumerate(self.men) if m.patient == k)
            self.men[i].helping = False
            self.news.append(("preluat", i))
        for i, man in enumerate(self.men):
            was = man.done
            name = man.step(dt)
            if man.done and not was:
                self.news.append(("ajuns", i))
                if self.aid is not None:
                    man.helping = True
                    self.aid.start(man.patient)
            c, s = math.cos(man.yaw + math.pi / 2), math.sin(man.yaw + math.pi / 2)  # modelul privește spre −y
            self.op[i].Set(self._Gf.Matrix4d(c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, float(man.xy[0]), float(man.xy[1]), 0, 1))
            if name != self.shown[i]:
                for n, show in ((self.shown[i], False), (name, True)):
                    if n is not None:
                        im = self._UG.Imageable(self.stage.GetPrimAtPath(f"{ROOT}/om_{i}/{n}"))
                        (im.MakeVisible if show else im.MakeInvisible)()
                self.shown[i] = name
