"""Oamenii din scenă: victima și salvatorii, cu modelele 3D de la NVIDIA (Isaac/People), puse în poziția dorită.

Modelul are schelet; aici se calculează o singură dată poziția (linear blend skinning în numpy) și se scrie în scenă
ca mesh static. Fișierele NVIDIA nu sunt în repo: se descarcă de pe serverul de asset-uri la prima rulare.
Doar decor, fără coliziuni; pentru fizică victima rămâne capsula din `mission_env_cfg.py`, invizibilă.
"""
from __future__ import annotations

import numpy as np

PEOPLE = "Isaac/People/Characters"
VICTIM = f"{PEOPLE}/F_Business_02/F_Business_02.usd"
VICTIM2 = f"{PEOPLE}/M_Medical_01/M_Medical_01.usd"
RESCUER = f"{PEOPLE}/original_male_adult_construction_05/male_adult_construction_05.usd"
WAITING = ((-14.6, 2.3), (-14.2, -2.5))  # unde așteaptă salvatorii, de o parte și de alta a intrării
# textura salvatorului e albă; culorile hainelor vin din nuanță (ca uniforma robotului: roșu și bleumarin)
RESCUER_TINT = {
    "opaque__fabric__safetyvest": (0.72, 0.05, 0.03), "opaque__plastic__hardhat": (0.75, 0.04, 0.03),
    "opaque__fabric__jeans": (0.07, 0.10, 0.24), "opaque__fabric__tshirt": (0.05, 0.07, 0.17),
    "opaque__leather__workboots": (0.10, 0.09, 0.09), "retro__reflective__safetyvest": (0.95, 0.95, 0.85),
}

# rotații [grade] ale articulațiilor, în axele modelului în picioare: x = spre stânga lui, y = spre spate, z = în sus
POSE_VICTIM = {  # întinsă pe spate, un genunchi îndoit, capul spre robot, un antebraț ridicat
    "L_Thigh": (-40, 0, -6), "L_Calf": (82, 0, 0), "L_Foot": (-10, 0, 0),
    "R_Thigh": (0, 0, 10), "R_Calf": (3, 0, 0), "R_Foot": (30, 0, 0),
    "L_Upperarm": (0, 48, 0), "L_Forearm": (-75, 0, -20),
    "R_Upperarm": (0, -62, 0), "R_Forearm": (-28, 0, 35),
    "Head": (8, 0, 24), "Spine01": (-6, 0, 5),
}
POSE_VICTIM2 = {  # inconștient, pe spate, picioarele întinse, un braț peste piept, capul căzut într-o parte
    "L_Thigh": (0, 0, -9), "L_Foot": (32, 0, 0), "R_Thigh": (-14, 0, 12), "R_Calf": (30, 0, 0), "R_Foot": (26, 0, 0),
    "L_Upperarm": (0, 58, 0), "L_Forearm": (-18, 0, -8), "R_Upperarm": (0, -52, 0), "R_Forearm": (-14, 0, 30),
    "Head": (4, 0, -38),
}
POSE_STAND = {"L_Upperarm": (0, 72, 0), "R_Upperarm": (0, -72, 0), "L_Forearm": (-12, 0, 0), "R_Forearm": (-12, 0, 0)}
POSE_RADIO = {"L_Upperarm": (0, 72, 0), "L_Forearm": (-14, 0, 0), "R_Upperarm": (0, -68, 0),
              "R_Forearm": (-125, 0, 25), "Head": (6, 0, -12), "R_Thigh": (0, 0, -8)}


def euler(rpy_deg) -> np.ndarray:
    a, b, c = np.radians(rpy_deg)
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rz @ ry @ rx


def posed_person(path: str, pose: dict) -> list[dict]:
    """Mesh-urile modelului în poziția `pose`: listă de {name, points, counts, indices, st, tint, tex}, în metri."""
    own = RESCUER_TINT if RESCUER.rpartition("/")[2] in str(path) else {}
    from pxr import Usd, UsdGeom, UsdShade, UsdSkel  # noqa: PLC0415

    stage = Usd.Stage.Open(path)
    skel = next(UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))
    joints = [str(j) for j in skel.GetJointsAttr().Get()]
    index = {j: i for i, j in enumerate(joints)}
    parent = [index.get(j.rpartition("/")[0], -1) for j in joints]
    p0 = np.array([np.array(m)[3, :3] for m in skel.GetBindTransformsAttr().Get()])
    rot, pos = np.zeros((len(joints), 3, 3)), np.zeros((len(joints), 3))
    for i, j in enumerate(joints):  # părinții sunt înaintea copiilor în USD
        k = parent[i]
        r_parent, base = (rot[k], pos[k] + rot[k] @ (p0[i] - p0[k])) if k >= 0 else (np.eye(3), p0[i])
        name = j.rpartition("/")[2]
        turn = pose.get(name)
        rot[i] = r_parent if turn is None else r_parent @ (turn if isinstance(turn, np.ndarray) else euler(turn))
        pos[i] = base
    out = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh, bind = UsdGeom.Mesh(prim), UsdSkel.BindingAPI(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        g = np.array(bind.GetGeomBindTransformAttr().Get() or np.eye(4))
        pts = pts @ g[:3, :3] + g[3, :3]
        ji, jw = bind.GetJointIndicesPrimvar(), bind.GetJointWeightsPrimvar()
        n = ji.GetElementSize()
        ids = np.array(ji.Get()).reshape(-1, n)
        w = np.array(jw.Get()).reshape(-1, n)
        w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
        order = bind.GetJointsAttr().Get()
        if order:
            ids = np.array([index[str(j)] for j in order])[ids]
        new = np.zeros_like(pts)
        for k in range(n):
            i = ids[:, k]
            new += w[:, k : k + 1] * (pos[i] + np.einsum("nij,nj->ni", rot[i], pts - p0[i]))
        st = np.array(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st0").ComputeFlattened())  # câte unul pe colț de față
        shader = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPrim().GetChild("Shader")
        tint = shader.GetAttribute("inputs:diffuse_tint").Get() if shader.GetAttribute("inputs:diffuse_tint") else None
        tex = {k: shader.GetAttribute(f"inputs:{a}").Get().path.replace("./", "") for k, a in
               (("base", "diffuse_texture"), ("normal", "normalmap_texture"), ("orm", "ORM_texture"))}
        out.append({
            "name": prim.GetName(), "points": new,
            "counts": np.array(mesh.GetFaceVertexCountsAttr().Get()),
            "indices": np.array(mesh.GetFaceVertexIndicesAttr().Get()),
            "st": st, "tint": own.get(prim.GetName()) or (tuple(tint) if tint else (1.0, 1.0, 1.0)), "tex": tex,
        })
    return out


def place(meshes: list[dict], rot: np.ndarray, xy: tuple[float, float], z: float = 0.0) -> list[dict]:
    """Rotește omul, îl așază cu punctul cel mai de jos la `z` și îl centrează la `xy`."""
    pts = [m["points"] @ rot.T for m in meshes]
    lo, hi = np.min([p.min(0) for p in pts], 0), np.max([p.max(0) for p in pts], 0)
    shift = np.array([xy[0] - (lo[0] + hi[0]) / 2, xy[1] - (lo[1] + hi[1]) / 2, z - lo[2]])
    return [{**m, "points": p + shift} for m, p in zip(meshes, pts)]
