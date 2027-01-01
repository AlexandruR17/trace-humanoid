"""Cărămizile și bucățile de beton de pe jos: unde sunt, cum le recunoaște robotul și cum le ocolește.

În fizică sunt corpuri rigide libere, cu masă și frecare: dacă robotul calcă pe una sau o lovește, ea se mișcă. Robotul nu
știe unde sunt. Le află din punctele camerei de adâncime (zgomot ca la RealSense D435, crește cu pătratul distanței) și le
trece într-o hartă cu celule de 5 cm. Felul obiectului îl hotărăște din mărimea măsurată, nu cu o rețea neuronală.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt, label

BRICK, BLOCK = (0.25, 0.12, 0.065), (0.30, 0.22, 0.14)  # [m] cărămidă plină; bucată de beton
MASS = {BRICK: 3.5, BLOCK: 15.0}  # [kg]
LAYOUT = [  # (fel, x, y, rotație), în lume
    (BRICK, -14.6, 0.08, 0.4), (BRICK, -13.9, -0.55, 1.9), (BLOCK, -12.6, -0.12, 0.7), (BRICK, -11.6, 0.35, 2.5),
    (BRICK, -8.8, 0.15, 1.2), (BLOCK, -7.5, -0.30, 0.2), (BRICK, -2.6, 0.42, 0.9), (BRICK, -1.9, -0.85, 0.1),
    (BRICK, 2.1, 0.15, 0.6), (BLOCK, 2.5, -0.75, 1.0), (BRICK, 6.2, -0.45, 2.2), (BRICK, 9.0, -0.35, 0.3),
    (BRICK, 10.4, -0.55, 1.4),
]

RES = 0.05  # [m] celula hărții
X0, X1, Y = -19.0, 13.0, 2.6
LOW, GROUND, TALL = 0.035, 0.025, 0.35  # [m] de la ce înălțime e obstacol, până unde e podea, de unde e perete sau mobilă
CEILING = 0.60  # [m] ce e mai sus nu stă pe jos: în golurile joase camera vede și placa de deasupra
SEE = 3.5  # [m] mai departe, zgomotul e prea mare pentru o cărămidă
NOISE = 0.0038  # [1/m] abaterea distanței = NOISE · r²
CLOSE = 2.0  # [m] de aici se văd destule puncte ca să îi măsoare mărimea
SURE = 2  # voturi ca o celulă să fie ocupată
AHEAD, STEP = 3.0, 0.1  # [m] cât de departe planifică și pasul
SIDE, SIDE_YARD, ENTRANCE = 1.0, 1.5, -11.0  # [m] cât se abate cel mult de la axă: sub plăci, în curte; unde se termină curtea
SOFT = 0.25  # [m] peste distanța minimă, tot mai bine e mai departe
LOOK, GAIN = 0.55, 2.0  # [m] cât de departe pe drum e punctul urmărit; [1/s] cât de repede se întoarce spre el
WALK, CRAWL = 0.38, 0.45  # [m] distanța minimă de la mijlocul robotului la obstacol, în picioare și în patru labe


def name_of(size, height: float) -> str:
    """Ce pare să fie, după mărimea măsurată."""
    if 0.16 < max(size) < 0.36 and 0.045 < height < 0.09:
        return "cărămidă"
    return "bucată de beton" if height >= 0.09 else "moloz"


class Ground:
    """Harta obstacolelor joase și drumul printre ele."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.shape = (round((X1 - X0) / RES), round(2 * Y / RES))
        self.votes = np.zeros(self.shape)
        self.top = np.zeros(self.shape)  # [m] cea mai mare înălțime văzută
        self.found: list[dict] = []
        self.path = np.zeros((0, 2))

    def _cells(self, p):
        ij = np.floor((p[:, :2] - (X0, -Y)) / RES).astype(int)
        return ij, ((ij >= 0) & (ij < self.shape)).all(1)

    def see(self, frame: dict, cold: float = math.inf) -> list[dict]:
        """Un cadru de adâncime. Întoarce obstacolele recunoscute acum prima dată; ce e mai cald de `cold` e om, nu moloz."""
        o, r = frame["origin"], frame["range"].reshape(-1)
        p = frame["points"].reshape(-1, 3)
        near = (r < SEE) & (frame["temps"].reshape(-1) < cold)
        p, r = p[near], r[near]
        p = o + (p - o) * (1 + self.rng.normal(0, NOISE, len(r)) * r)[:, None]
        ij, ok = self._cells(p)
        up, down = ok & (p[:, 2] > LOW) & (p[:, 2] < CEILING), ok & (p[:, 2] < GROUND)
        hit, free = np.zeros(self.shape), np.zeros(self.shape)
        np.add.at(hit, tuple(ij[up].T), 1)
        np.add.at(free, tuple(ij[down].T), 1)
        self.votes = np.clip(self.votes + np.minimum(hit, 2) - 0.7 * ((hit == 0) & (free > 0)), -3, 8)
        np.maximum.at(self.top, tuple(ij[up].T), p[up, 2])
        self.top[self.votes <= 0] = 0.0
        return self._recognise(o)

    @property
    def occupied(self) -> np.ndarray:
        return self.votes >= SURE

    def _recognise(self, o) -> list[dict]:
        parts, _ = label(self.occupied, np.ones((3, 3)))
        new = []
        for k in np.unique(parts[parts > 0]):
            c = np.argwhere(parts == k)
            h = float(np.median(self.top[tuple(c.T)]))
            if len(c) < 3 or len(c) > 120 or h > TALL:  # prea puțin ca să fie sigur, ori perete sau mobilă
                continue
            xy = np.array([X0, -Y]) + (c + 0.5) * RES
            m = xy.mean(0)
            if np.linalg.norm(m - o[:2]) > CLOSE:
                continue
            axes = np.linalg.svd(xy - m, full_matrices=False)[2] if len(c) > 2 else np.eye(2)
            size = np.ptp((xy - m) @ axes.T, 0) + RES * 0.5  # celulele de pe margine sunt acoperite doar în parte
            item = {"x": float(m[0]), "y": float(m[1]), "marime": (float(size[0]), float(size[1])), "inaltime": h,
                    "fel": name_of(size, h), "celule": xy}
            old = next((f for f in self.found if math.hypot(f["x"] - m[0], f["y"] - m[1]) < 0.3), None)
            if old is not None:
                old.update(item)
            else:
                self.found.append(item)
                new.append(item)
        return new

    def coarse(self, x0: float, y0: float, shape, res: float) -> np.ndarray:
        """Celulele ocupate, pe grila hărții de căutare."""
        out = np.zeros(shape, bool)
        c = np.array([X0, -Y]) + (np.argwhere(self.occupied & (self.top < TALL)) + 0.5) * RES
        ij = np.floor((c - (x0, y0)) / res).astype(int)
        ok = ((ij >= 0) & (ij < shape)).all(1)
        out[tuple(ij[ok].T)] = True
        return out

    def plan(self, x: float, y: float, axis: float, keep: float):
        """Drumul cel mai bun pe următorii 3 m, mergând spre +x: departe de obstacole, aproape de axa intrării.

        Programare dinamică pe coloane. Dacă nu se poate trece la distanța `keep`, trece pe unde e cel mai departe de ele."""
        d = distance_transform_edt(~np.pad(self.occupied, 1))[1:-1, 1:-1] * RES if self.occupied.any() else np.full(self.shape, 9.0)
        xs = x + np.arange(0, AHEAD + 1e-6, STEP)
        side = SIDE_YARD if x < ENTRANCE else SIDE
        ys = np.arange(axis - side, axis + side + 1e-6, RES)
        gap = d[np.clip(((xs - X0) / RES).astype(int), 0, self.shape[0] - 1)][:, np.clip(((ys + Y) / RES).astype(int), 0, self.shape[1] - 1)]
        here = 40 * np.clip((keep - gap) / keep, 0, 1) + 2 * np.clip((keep + SOFT - gap) / SOFT, 0, 1) ** 2 + 0.25 * (ys - axis) ** 2
        here = here + 30 * np.clip(np.abs(ys - axis) - SIDE, 0, 1) * (xs[:, None] > ENTRANCE + 1.0)
        cost = np.where(np.abs(ys - y) <= RES, 0.0, np.inf)
        if not np.isfinite(cost).any():
            cost[np.argmin(np.abs(ys - y))] = 0.0
        back = np.zeros((len(xs), len(ys)), int)
        for i in range(1, len(xs)):
            options = np.full((3, len(ys)), np.inf)
            options[0, 1:], options[1], options[2, :-1] = cost[:-1] + 0.25, cost, cost[1:] + 0.25
            k = options.argmin(0)
            back[i], cost = np.arange(len(ys)) + k - 1, options[k, np.arange(len(ys))] + here[i]
        j, out = int(np.argmin(cost)), []
        for i in range(len(xs) - 1, -1, -1):
            out.append((xs[i], ys[j]))
            j = back[i, j]
        p = np.array(out[::-1])
        w = np.pad(p[:, 1], 2, mode="edge")
        p[:, 1] = sum(w[i:len(p) + i] for i in range(5)) / 5
        self.path = p
        return p

    def aim(self, x: float, look: float) -> tuple[float, float] | None:
        """Punctul de pe drum aflat cu `look` metri mai în față."""
        if not len(self.path):
            return None
        return x + look, float(np.interp(x + look, self.path[:, 0], self.path[:, 1]))

    def visible(self, pos, yaw: float) -> list[tuple[str, np.ndarray]]:
        """Obstacolele din fața camerei, la cel mult 3 m: (text, puncte) pentru chenarul din camera robotului."""
        out = []
        for f in self.found:
            d = np.array([f["x"] - pos[0], f["y"] - pos[1]])
            far = float(np.hypot(*d))
            if 0.4 < far < 3.0 and d @ (math.cos(yaw), math.sin(yaw)) > 0.8 * far:
                c = f["celule"]
                out.append((f"OBSTACOL: {f['fel'].upper()}".replace("Ă", "A"), np.vstack([np.c_[c, np.zeros(len(c))], np.c_[c, np.full(len(c), f["inaltime"])]])))
        return out


class Bricks:
    """Corpurile rigide din simulare: pozițiile lor pentru senzor și, la final, ce s-a atins (adevărul, nu îl știe robotul)."""

    def __init__(self, scene, sensors):
        self.assets = [scene[f"brick_{i}"] for i in range(len(LAYOUT))]
        self.sensors, self.first, self.near = sensors, None, math.inf
        self.index = []
        for size, x, y, yaw in LAYOUT:
            self.index.append(len(sensors.c))
            sensors.add_box(size, (x, y, size[2] / 2), yaw)

    def sync(self):
        """Mută cutiile pe care le vede camera acolo unde sunt acum corpurile."""
        import isaaclab.utils.math as mu  # noqa: PLC0415

        now = []
        for i, a in zip(self.index, self.assets):
            p = np.asarray(a.data.root_pos_w.torch[0].cpu().numpy(), float)
            self.sensors.c[i] = p
            self.sensors.r[i] = np.asarray(mu.matrix_from_quat(a.data.root_quat_w.torch[0]).cpu().numpy()).reshape(3, 3).T
            now.append(p)
        self.now = np.array(now)
        if self.first is None:
            self.first = self.now.copy()

    def feet(self, points):
        """Cea mai mică distanță dintre mijlocul unei tălpi și marginea unei cărămizi [m]."""
        for p in points:
            q = np.einsum("nij,nj->ni", self.sensors.r[self.index], p - self.now)
            out = np.maximum(np.abs(q) - self.sensors.half[self.index], 0)
            self.near = min(self.near, float(np.hypot(out[:, 0], out[:, 1]).min()))

    def moved(self) -> int:
        return int((np.linalg.norm(self.now - self.first, axis=1) > 0.03).sum())


def brick_cfg(name: str, size):
    """Un corp rigid liber, cu aspect de cărămidă sau de beton spart."""
    import isaaclab.sim as sim_utils  # noqa: PLC0415
    from isaaclab.assets import RigidObjectCfg  # noqa: PLC0415

    spawn = sim_utils.CuboidCfg(
        func=spawn_brick, size=size,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=MASS[size]), collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.65, restitution=0.05),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.22, 0.13) if size == BRICK else (0.5, 0.49, 0.46), roughness=0.95),
    )
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=spawn)


def spawn_brick(prim_path: str, cfg, translation=None, orientation=None, **kwargs):
    """Cutia pentru fizică; peste ea, o bucată cu colțuri ciobite. Dacă aspectul nu reușește, rămâne cutia."""
    from isaaclab.sim.spawners.shapes import spawn_cuboid  # noqa: PLC0415

    prim = spawn_cuboid(prim_path, cfg, translation, orientation, **kwargs)
    try:
        from isaaclab.sim.utils.stage import get_current_stage  # noqa: PLC0415

        chip(get_current_stage(), str(prim.GetPath()), tuple(cfg.size))
    except Exception as e:  # noqa: BLE001
        print(f"[TRACE] aspectul cărămizii nu s-a putut pune ({type(e).__name__}: {e}); rămâne o cutie")
    return prim


def chip(stage, path: str, size):
    from isaaclab.utils.assets import retrieve_file_path  # noqa: PLC0415
    from pxr import UsdGeom  # noqa: PLC0415

    from . import visuals  # noqa: PLC0415

    rng = np.random.default_rng(sum(path.encode()) % 1000 if size == BLOCK else 3)
    what = "caramida_bucata" if size == BRICK else "beton"
    spec = visuals.MATERIALS["beton"] | ({"tint": (0.62, 0.27, 0.17)} if size == BRICK else {})
    mat = visuals.make_material(stage, f"/World/TraceVisual/moloz/Looks/{what}", spec, visuals.assets_root(), False, retrieve_file_path)
    mesh = visuals.chunk(size, (0, 0, 0), (0, 0, 0), rng, 0.12 if size == BRICK else 0.4)
    visuals.write_trimesh(stage, f"{path}/aspect", mesh, mat, 0.5)
    box = stage.GetPrimAtPath(f"{path}/geometry")
    if box.IsValid():
        UsdGeom.Imageable(box).MakeInvisible()
