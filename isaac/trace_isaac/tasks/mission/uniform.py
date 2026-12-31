"""Uniforma robotului și pachetul de ajutor de pe spate.

Vesta, casca și benzile reflectorizante sunt piese subțiri, doar vizuale, prinse de corpurile robotului la încărcare,
înainte să pornească fizica: se mișcă odată cu el și nu schimbă nici masa, nici coliziunile. Forma vestei urmează
conturul trunchiului G1 (`assets/uniforma/uniforma.npz`). E un costum de proiect: nu folosește emblema oficială IGSU.

Pachetul (radio, apă, folie termică) și lumina de semnalizare stau pe spate, sub text. La lăsare, piesa de pe spate
dispare și cade un corp rigid adevărat, cu aceeași formă; masa trunchiului scade cu masa lui.
"""
from __future__ import annotations

import math
import os

import numpy as np

from .visuals import box_uv, make_material, write_mesh

FOLDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "uniforma"))
KIT_SIZE, KIT_MASS, KIT_POS = (0.075, 0.155, 0.115), 0.40, (-0.133, -0.030, 0.064)  # [m], [kg], față de trunchi
LIGHT_R, LIGHT_H, LIGHT_MASS, LIGHT_POS = 0.028, 0.060, 0.10, (-0.125, 0.080, 0.045)

LOOKS = {
    "rosu": dict(color=(0.60, 0.035, 0.025), rough=0.65),
    "bleumarin": dict(color=(0.022, 0.032, 0.075), rough=0.6),
    "negru": dict(color=(0.02, 0.02, 0.022), rough=0.7),
    "reflectorizant": dict(color=(0.86, 0.87, 0.80), rough=0.25, metal=0.35),
    "portocaliu": dict(color=(0.90, 0.26, 0.02), rough=0.55),
    "galben": dict(color=(1.0, 0.62, 0.02), rough=0.3),
    "spate": dict(tex={"base": "spate.png"}, rough=0.6),
    "piept": dict(tex={"base": "piept.png"}, rough=0.6),
    "pachet": dict(tex={"base": "pachet.png"}, rough=0.6),
}
NAVY = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch",
        "elbow_roll")


def _looks(stage, root: str, names, preview: bool) -> dict:
    out = {}
    for n in names:
        spec = dict(LOOKS[n])
        if "tex" in spec:
            spec["tex"] = {"base": os.path.join(FOLDER, spec["tex"]["base"])}
        out[n] = make_material(stage, f"{root}/{n}", spec, "", preview)
    return out


def _put(stage, path, v, f, mat, uv=None):
    if uv is None:
        uv = box_uv(np.asarray(v)[f], 1.0)
    g = write_mesh(stage, path, np.asarray(v), np.full(len(f), 3), np.asarray(f).reshape(-1), uv, mat, smooth=True)
    g.CreateDoubleSidedAttr(True)
    return g


def _box(size, center=(0.0, 0.0, 0.0)):
    """(vârfuri, fețe) pentru o cutie cu fețe separate, ca normalele să rămână drepte."""
    v, f = [], []
    for ax in range(3):
        for s in (-1, 1):
            a, b = (ax + 1) % 3, (ax + 2) % 3
            q = np.zeros((4, 3))
            q[:, ax], q[:, a], q[:, b] = s, np.array([-1, 1, 1, -1]) * s, [-1, -1, 1, 1]
            f += [[len(v), len(v) + 1, len(v) + 2], [len(v), len(v) + 2, len(v) + 3]]
            v += list(q * np.asarray(size) / 2 + center)
    return np.array(v), np.array(f)


def _cylinder(r, h, center=(0.0, 0.0, 0.0), n=20):
    import trimesh  # noqa: PLC0415

    m = trimesh.creation.cylinder(r, h, sections=n)
    tri = m.triangles + np.asarray(center)
    return tri.reshape(-1, 3), np.arange(3 * len(tri)).reshape(-1, 3)


def draw_kit(stage, path: str, mats: dict):
    """Pachetul, centrat în origine: cutie portocalie, două chingi, etichetă pe fața dinspre exterior (−x)."""
    sx, sy, sz = KIT_SIZE
    _put(stage, f"{path}/cutie", *_box(KIT_SIZE), mats["portocaliu"])
    for i, y in enumerate((-0.36, 0.36)):
        _put(stage, f"{path}/chinga_{i}", *_box((sx + 0.004, 0.016, sz + 0.004), (0, y * sy, 0)), mats["negru"])
    x, y, z = -sx / 2 - 0.0025, 0.29 * sy, 0.44 * sz
    v = np.array([(x, y, -z), (x, -y, -z), (x, -y, z), (x, y, z)])
    _put(stage, f"{path}/eticheta", v, np.array([[0, 1, 2], [0, 2, 3]]), mats["pachet"],
         np.array([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)], float))


def draw_light(stage, path: str, mats: dict):
    _put(stage, f"{path}/soclu", *_cylinder(LIGHT_R, LIGHT_H * 0.35, (0, 0, -0.325 * LIGHT_H)), mats["negru"])
    _put(stage, f"{path}/glob", *_cylinder(LIGHT_R * 0.85, LIGHT_H * 0.65, (0, 0, 0.175 * LIGHT_H)), mats["galben"])


def dress(stage, robot: str, preview: bool = False):
    """Îmbracă robotul de la calea `robot`."""
    from pxr import Gf, UsdGeom, UsdShade  # noqa: PLC0415

    looks = f"{robot}/torso_link/uniforma/Looks"
    UsdGeom.Scope.Define(stage, looks)
    mats = _looks(stage, looks, LOOKS, preview)
    data = np.load(os.path.join(FOLDER, "uniforma.npz"))
    for key in [k[:-2] for k in data.files if k.endswith("|f")]:
        name, link, look = key.split("|")
        if stage.GetPrimAtPath(f"{robot}/{link}"):
            uv = data[f"{key}|uv"] if f"{key}|uv" in data.files else None
            _put(stage, f"{robot}/{link}/uniforma/{name}", data[f"{key}|v"], data[f"{key}|f"], mats[look], uv)
    for side in ("left", "right"):  # „pantalonii”, mânecile și bocancii: doar altă culoare
        for part, look in [(p, "bleumarin") for p in NAVY] + [("ankle_pitch", "negru"), ("ankle_roll", "negru")]:
            prim = stage.GetPrimAtPath(f"{robot}/{side}_{part}_link/visuals")
            if prim:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[look], UsdShade.Tokens.strongerThanDescendants)
    for part in ("pelvis", "pelvis_contour_link"):
        prim = stage.GetPrimAtPath(f"{robot}/{part}/visuals")
        if prim:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats["bleumarin"], UsdShade.Tokens.strongerThanDescendants)
    for name, pos, draw in (("pachet", KIT_POS, draw_kit), ("lumina", LIGHT_POS, draw_light)):
        xf = UsdGeom.Xform.Define(stage, f"{robot}/torso_link/uniforma/{name}")
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        draw(stage, str(xf.GetPath()), mats)


def spawn_dressed_g1(prim_path: str, cfg, translation=None, orientation=None, **kwargs):
    """Ca `spawn_from_usd`, apoi uniforma. Fără uniformă dacă ceva nu merge: costumul nu trebuie să oprească misiunea."""
    from isaaclab.sim.spawners.from_files import spawn_from_usd  # noqa: PLC0415
    from isaaclab.sim.utils.stage import get_current_stage  # noqa: PLC0415

    prim = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    try:
        dress(get_current_stage(), str(prim.GetPath()))
    except Exception as e:  # noqa: BLE001
        print(f"[TRACE] uniforma nu s-a putut pune ({type(e).__name__}: {e}); robotul rămâne fără ea")
    return prim


class Drops:
    """Piesele lăsate jos: ascunde piesa de pe spate, eliberează corpul rigid și îi arată forma."""

    ITEMS = {"pachet": ("kit", KIT_POS, KIT_SIZE), "lumina": ("beacon", LIGHT_POS, (2 * LIGHT_R, 2 * LIGHT_R, LIGHT_H))}

    def __init__(self, env, stage):
        from pxr import Gf, Sdf, UsdGeom, UsdLux  # noqa: PLC0415

        self.env, self._Gf, self._UG, self.down = env, Gf, UsdGeom, {}
        self.robot_mass_left = KIT_MASS + LIGHT_MASS
        self.back = {n: p for p in stage.Traverse() for n in self.ITEMS
                     if str(p.GetPath()).endswith(f"torso_link/uniforma/{n}")}
        root = "/World/TraceVisual/lasate"
        mats = _looks(stage, f"{root}/Looks", ("portocaliu", "negru", "galben", "pachet"), False)
        self.op = {}
        for name, draw in (("pachet", draw_kit), ("lumina", draw_light)):
            xf = UsdGeom.Xform.Define(stage, f"{root}/{name}")
            self.op[name] = xf.AddTransformOp()
            draw(stage, str(xf.GetPath()), mats)
            xf.MakeInvisible()
        self.glow = UsdLux.SphereLight.Define(stage, f"{root}/lumina/bec")
        self.glow.CreateRadiusAttr(0.02)
        self.glow.CreateColorAttr(Gf.Vec3f(1.0, 0.45, 0.05))
        self.glow.CreateIntensityAttr(0.0)
        self.glow.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        self.glow.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.06))
        self.on = None
        for prim in stage.Traverse():  # corpurile rigide sunt doar pentru fizică
            if prim.GetName() in ("Kit", "Beacon"):
                UsdGeom.Imageable(prim).MakeInvisible()

    def release(self, what: str, torso_id: int, heading: float):
        """Zăvorul se deschide: corpul pornește exact din locul de pe spate, împins ușor înapoi."""
        import isaaclab.utils.math as mu  # noqa: PLC0415
        import torch  # noqa: PLC0415

        name, pos, _ = self.ITEMS[what]
        asset, data = self.env.scene[name], self.env.scene["robot"].data
        p, q = data.body_pos_w.torch[0, torso_id], data.body_quat_w.torch[0, torso_id]
        start = p + mu.quat_apply(q, torch.tensor(pos, device=p.device, dtype=p.dtype))
        ids = torch.arange(1, device=p.device)
        asset.write_root_pose_to_sim_index(root_pose=torch.cat([start, q]).unsqueeze(0), env_ids=ids)
        vel = data.body_lin_vel_w.torch[0, torso_id].clone()
        vel[0] -= 0.35 * math.cos(heading)
        vel[1] -= 0.35 * math.sin(heading)
        asset.write_root_velocity_to_sim_index(
            root_velocity=torch.cat([vel, torch.zeros_like(vel)]).unsqueeze(0), env_ids=ids)
        if what in self.back:
            self._UG.Imageable(self.back[what]).MakeInvisible()
        self.down[what] = asset
        self._UG.Imageable(self.op[what].GetAttr().GetPrim()).MakeVisible()
        self._lighter(torso_id, KIT_MASS if what == "pachet" else LIGHT_MASS)

    def _lighter(self, torso_id: int, mass: float):
        import torch  # noqa: PLC0415

        robot = self.env.scene["robot"]
        try:
            m = robot.data.body_mass.torch[:1, torso_id:torso_id + 1].clone() - mass
            robot.set_masses_index(masses=m, body_ids=torch.tensor([torso_id], device=m.device),
                                   env_ids=torch.arange(1, device=m.device))
        except Exception as e:  # noqa: BLE001
            print(f"[TRACE] masa trunchiului a rămas cu {mass} kg în plus ({type(e).__name__}: {e})")

    def position(self, what: str) -> tuple[float, float, float] | None:
        if what not in self.down:
            return None
        return tuple(float(v) for v in self.down[what].data.root_pos_w.torch[0])

    def update(self, t: float):
        import isaaclab.utils.math as mu  # noqa: PLC0415

        for name, asset in self.down.items():
            m = np.eye(4)
            m[:3, :3] = np.asarray(mu.matrix_from_quat(asset.data.root_quat_w.torch[0]).cpu().numpy()).reshape(3, 3).T
            m[3, :3] = asset.data.root_pos_w.torch[0].cpu().numpy()
            self.op[name].Set(self._Gf.Matrix4d(m.tolist()))
        if "lumina" in self.down:  # clipește o dată pe secundă
            on = t % 1.0 < 0.35
            if on != self.on:
                self.on = on
                self.glow.GetIntensityAttr().Set(250000.0 if on else 0.0)
