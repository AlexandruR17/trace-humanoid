"""Camera și vizualizarea pentru scriptul de misiune.

Probleme rezolvate:
  - o cameră legată rigid de robot nu mai vede nimic când robotul intră sub plăci (îl acoperă moloz și plăci);
  - camera trebuie să poată fi mutată de mână.

Ce oferă:
  - urmărire din spate, la o înălțime care coboară automat sub plafonul din dreptul robotului și al camerei;
  - urmărire laterală și de sus, cu blocul afișat „în secțiune” (fără peretele dinspre cameră și fără nimic
    deasupra traseului), ca o machetă tăiată;
  - mod liber: camera nu mai e mutată de script, se controlează cu mouse-ul;
  - o lanternă pe robot (sub plăci e întuneric).

Secțiunea e doar vizuală: mesh-ul de teren original (cu coliziuni, văzut de scanere) e ascuns, iar în locul lui
se afișează două copii vizuale (întreagă / în secțiune). Fizica și senzorii nu se schimbă.

Taste (în fereastra Isaac):
  C  urmărire pornită / oprită (oprită = cameră liberă, cu mouse-ul)
  1  urmărire din spate        2  urmărire laterală (secțiune)        3  de sus (secțiune)
  V  blocul întreg / în secțiune
  L  lanterna pornită / oprită
"""
from __future__ import annotations

import math
import time

import numpy as np
import trimesh

CONCRETE = (0.58, 0.56, 0.53)
HELP = (
    "[TRACE] cameră:  C = urmărire / cameră liberă   1 = din spate   2 = lateral   3 = de sus   "
    "V = bloc întreg / secțiune   L = lanternă"
)


def _write_mesh(stage, path: str, mesh: trimesh.Trimesh, color):
    from pxr import Gf, UsdGeom, Vt  # noqa: PLC0415

    geom = UsdGeom.Mesh.Define(stage, path)
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
    geom.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
    geom.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(mesh.faces, dtype=np.int32).flatten().tolist()))
    geom.CreateSubdivisionSchemeAttr("none")
    geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return geom


class MissionViewer:
    def __init__(self, env, meshes_world: list[trimesh.Trimesh], floor_size: tuple[float, float],
                 follow: bool = True, cut_y: float = -1.55, cut_z: float = 0.6, site_cfg=None, city_cfg=None,
                 pov: bool = True, thermal: bool = False, rescuers: bool = True):
        import carb  # noqa: PLC0415
        import omni.appwindow  # noqa: PLC0415
        from pxr import Gf, Sdf, UsdGeom, UsdLux  # noqa: PLC0415

        from isaaclab.sim.utils.stage import get_current_stage  # noqa: PLC0415

        self.env = env
        self.follow = follow
        self.mode = "spate"
        self.lamp_on = True
        self.cut = False
        self._Gf, self._UsdGeom = Gf, UsdGeom
        stage = self.stage = get_current_stage()

        # cutii aproximative pentru „cât e plafonul deasupra punctului (x, y)”
        b = np.array([m.bounds.flatten() for m in meshes_world])
        self.boxes = b[b[:, 2] > 0.2]  # doar ce e deasupra solului (plăci, pereți)

        # --- blocul cu aspect realist (`visuals.py`); dacă modelele NVIDIA nu se pot încărca, rămân piesele gri
        self.full_prim = self.cut_prim = None
        if site_cfg is not None:
            from .visuals import spawn_site  # noqa: PLC0415

            print("[TRACE] construiesc decorul realist (prima dată descarcă modelele și texturile NVIDIA)...")
            try:
                self.full_prim = spawn_site(stage, "/World/TraceDecor", site_cfg)
            except Exception as e:  # noqa: BLE001  (decorul nu trebuie să oprească misiunea)
                print(f"[TRACE] decorul realist nu s-a putut încărca ({type(e).__name__}: {e}); folosesc scena simplă")
                stage.RemovePrim("/World/TraceDecor")
            else:
                for prim in stage.Traverse():  # capsula victimei rămâne doar pentru fizică
                    if prim.GetName() in ("Victim", "Victim2"):
                        UsdGeom.Imageable(prim).MakeInvisible()
        if self.full_prim is not None and city_cfg is not None:
            from .city import spawn_realistic_city  # noqa: PLC0415

            try:
                spawn_realistic_city(stage, "/World/TraceOras", city_cfg)
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] cartierul cu texturi nu s-a putut încărca ({type(e).__name__}: {e}); rămâne cel simplu")
                stage.RemovePrim("/World/TraceOras")
            else:
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/City")).MakeInvisible()
        if self.full_prim is None:
            self._simple_site(stage, meshes_world, floor_size, cut_y, cut_z)
        # ascunde mesh-ul de teren original (rămâne pentru fizică și scanere)
        for prim in stage.Traverse():
            if str(prim.GetPath()).startswith("/World/ground") and prim.IsA(UsdGeom.Mesh):
                UsdGeom.Imageable(prim).MakeInvisible()
        self._apply_cut()

        # --- salvatorii care vor intra după raport (doar cu decorul realist)
        self.rescuers = None
        if rescuers and site_cfg is not None and self.cut_prim is None:
            from isaaclab.utils.assets import retrieve_file_path  # noqa: PLC0415

            from .rescuers import ROOT, Rescuers  # noqa: PLC0415
            from .visuals import assets_root  # noqa: PLC0415

            try:
                self.rescuers = Rescuers(stage, assets_root(), retrieve_file_path)
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] salvatorii nu s-au putut încărca ({type(e).__name__}: {e}); misiunea se oprește la raport")
                stage.RemovePrim(ROOT)

        # --- lanterna robotului
        self.lamp = UsdLux.SphereLight.Define(stage, "/World/TraceVisual/lanterna")
        self.lamp.CreateIntensityAttr(60000.0)
        self.lamp.CreateRadiusAttr(0.06)
        self.lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.85))
        self.lamp.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        self.lamp_xf = UsdGeom.XformCommonAPI(self.lamp.GetPrim())

        # --- camera de pe capul robotului, în dreapta ferestrei
        self.robot_view = None
        if pov:
            from .robot_view import RobotView  # noqa: PLC0415

            try:
                self.robot_view = RobotView(stage, thermal)
            except Exception as e:  # noqa: BLE001  (fereastra nu trebuie să oprească misiunea)
                print(f"[TRACE] camera robotului nu s-a putut deschide ({type(e).__name__}: {e})")

        # --- tastatura
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_key)
        self._carb = carb
        print(HELP)

    def wait_loaded(self, timeout: float = 300.0):
        """Desenează cadre fără să miște fizica până se încarcă materialele, ca misiunea să nu pornească blocată."""
        import omni.usd  # noqa: PLC0415

        sim, ctx = self.env.sim, omni.usd.get_context()
        draw = getattr(sim, "step_visualization", None) or sim.render
        print("[TRACE] încarc materialele; la prima rulare poate dura câteva minute, fereastra pare blocată...")
        t0 = t_print = time.time()
        idle = 0
        while idle < 10 and sim.is_running():
            c0 = time.time()
            draw()
            busy = ctx.get_stage_loading_status()[2] > 0 or time.time() - c0 > 1.0  # cadru lent = încă se compilează
            idle = 0 if busy else idle + 1
            if time.time() - t_print > 10.0:
                t_print = time.time()
                print(f"[TRACE]   încă se încarcă ({t_print - t0:.0f} s)")
            if time.time() - t0 > timeout:
                print("[TRACE] încărcarea durează prea mult; pornesc oricum misiunea")
                return
        print(f"[TRACE] scena e încărcată ({time.time() - t0:.0f} s)")

    def _simple_site(self, stage, meshes_world, floor_size, cut_y, cut_z):
        """Copiile vizuale simple ale blocului: întreg și în secțiune, într-o singură culoare."""
        floor = trimesh.creation.box((floor_size[0], floor_size[1], 0.02))
        floor.apply_translation((0.0, 0.0, -0.01))
        full = trimesh.util.concatenate([floor, *meshes_world])
        cut = trimesh.util.concatenate(
            [floor] + [m for m in meshes_world if m.bounds[1][1] > cut_y and m.bounds[0][2] < cut_z]
        )
        self.full_prim = _write_mesh(stage, "/World/TraceVisual/bloc_intreg", full, CONCRETE).GetPrim()
        self.cut_prim = _write_mesh(stage, "/World/TraceVisual/bloc_sectiune", cut, CONCRETE).GetPrim()

    # ------------------------------------------------------------------------------------------
    def _apply_cut(self):
        UG = self._UsdGeom
        if self.cut_prim is not None:  # la decorul realist se ascund doar piesele de deasupra traseului
            (UG.Imageable(self.cut_prim).MakeVisible if self.cut else UG.Imageable(self.cut_prim).MakeInvisible)()
        (UG.Imageable(self.full_prim).MakeInvisible if self.cut else UG.Imageable(self.full_prim).MakeVisible)()

    def _on_key(self, event, *args):
        if event.type != self._carb.input.KeyboardEventType.KEY_PRESS:
            return True
        k = event.input.name
        if k == "C":
            self.follow = not self.follow
            self._eye = None
            print(f"[TRACE] cameră: {'urmărire (' + self.mode + ')' if self.follow else 'liberă (mouse)'}")
        elif k in ("KEY_1", "NUMPAD_1", "1"):
            self.mode, self.follow, self.cut = "spate", True, False
        elif k in ("KEY_2", "NUMPAD_2", "2"):
            self.mode, self.follow, self.cut = "lateral", True, True
        elif k in ("KEY_3", "NUMPAD_3", "3"):
            self.mode, self.follow, self.cut = "sus", True, True
        elif k == "V":
            self.cut = not self.cut
        elif k == "L":
            self.lamp_on = not self.lamp_on
            self.lamp.GetIntensityAttr().Set(60000.0 if self.lamp_on else 0.0)
        else:
            return True
        self._apply_cut()
        return True

    def ceiling_at(self, x: float, y: float) -> float:
        b = self.boxes
        hit = (b[:, 0] <= x) & (x <= b[:, 3]) & (b[:, 1] <= y) & (y <= b[:, 4])
        return float(b[hit, 2].min()) if hit.any() else math.inf

    def update(self, pos: tuple[float, float, float], heading: float, head: tuple[float, float, float] | None = None):
        """`head`: poziția camerei de pe cap."""
        x, y, z = pos
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        # plafonul la robot și 1 m în fața lui (camera coboară din timp, înainte să intre sub placă)
        c_rob = min(self.ceiling_at(x, y), self.ceiling_at(x + cos_h, y + sin_h))
        # lanterna: puțin deasupra și în fața robotului, sub plafon
        lx, ly = x + 0.5 * math.cos(heading), y + 0.5 * math.sin(heading)
        lz = min(z + 0.45, min(c_rob, self.ceiling_at(lx, ly)) - 0.08)
        if head is not None:  # lanternă frontală: imediat deasupra camerei, ca să nu apară în imagine
            lx, ly, lz = head[0], head[1], min(head[2] + 0.09, self.ceiling_at(head[0], head[1]) - 0.08)
            if self.robot_view is not None:
                self.robot_view.update(head, heading)
        self.lamp_xf.SetTranslate(self._Gf.Vec3d(lx, ly, lz))
        if not self.follow:
            return
        if self.mode == "spate":
            ex, ey = x - 2.4 * math.cos(heading), y - 2.4 * math.sin(heading)
            h = min(1.7, min(c_rob, self.ceiling_at(ex, ey), self.ceiling_at((x + ex) / 2, (y + ey) / 2)) - 0.2)
            eye, target = (ex, ey, max(0.25, h)), (x + 0.8 * math.cos(heading), y + 0.8 * math.sin(heading), 0.35)
        elif self.mode == "lateral":
            ex, ey = x + 0.3, y - 3.4
            h = min(1.4, min(c_rob, self.ceiling_at(ex, ey)) - 0.2)
            eye, target = (ex, ey, max(0.25, h)), (x + 0.3, y, 0.4)
        else:  # sus
            eye, target = (x - 3.5, y - 3.5, 7.0), (x + 0.5, y, 0.3)
        # mișcare lină a camerei (fără salturi la intrarea sub plăci sau la schimbarea modului)
        eye, target = np.array(eye), np.array(target)
        if getattr(self, "_eye", None) is None:
            self._eye, self._target = eye, target
        self._eye = self._eye + 0.15 * (eye - self._eye)
        self._target = self._target + 0.15 * (target - self._target)
        self.env.sim.set_camera_view(tuple(self._eye.tolist()), tuple(self._target.tolist()))

    def close(self):
        self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub)
