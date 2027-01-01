"""Misiunea TRACE în blocul prăbușit: un G1 ajunge până la victimă, schimbând singur politica.

Cele patru moduri de deplasare (se aleg după spațiul liber de deasupra și din față):
  MERS        (MultiMode)  în picioare, spațiu liber ≥ 1.45 m.
  GHEMUIT     (MultiMode)  spațiu liber 1.0–1.45 m; înălțimea bazinului e coborâtă automat după tavan.
  PATRU_LABE  (ciclu fix)  spațiu liber < 1.0 m (`--quad_below`): se oprește, coboară printr-o secvență fixă și merge
                           cu un ciclu calculat (`trace_isaac/quad_gait.py`), fără antrenament. Dacă se răstoarnă,
                           politica Crawl îl aduce înapoi în patru labe. `--quad politica` = varianta veche, doar Crawl.
  RIDICARE    (StandUp; din patru labe: traiectorie calculată) după o cădere, dacă are loc să stea în picioare (≥ 1.45 m), sau când iese de sub
                           plăci (cer liber 2 s). Dacă a căzut sub o placă, se „ridică” în patru labe
                           (politica Crawl știe să se întoarcă de pe spate pe burtă și să se ridice pe palme).
  GASIT                    căutarea s-a încheiat (în coridorul simplu: la 1.3 m de victimă): se oprește.

În cartier robotul NU știe unde sunt victimele și nici câte sunt. După ce iese în camerele de la parter, ascultă, caută cu
camera termică și își face harta din adâncime (`trace_isaac/tasks/mission/search.py`): se apropie de fiecare sursă caldă și
decide dacă e om. Vorbește cu victima, îi măsoară respirația, îi lasă pachetul sau lumina (`care.py`), apoi scrie raportul cu drumul
și riscul clădirii în logs/trace_mission/<data_ora>_raport.html și .json. După raport intră salvatorii (`rescuers.py`).
În dreapta ferestrei se vede camera de pe cap și, sub ea, imaginea termică (`--fara_pov` le oprește).

Rulare (din C:\\dev\\IsaacLab):
    uv run --extra isaacsim python C:\\dev\\trace-humanoid\\isaac\\scripts\\trace_mission.py --viz kit physics=isaacsim_physx
  opțiuni: --scene coridor (scena simplă de test), --free_camera (cameră liberă),
           --decor simplu (fără texturi și modele NVIDIA, mai ușor pentru placa video),
           --fara_sunet, --fara_salvatori, --lumina 2 (interior mai luminos; în fereastră: tastele I, +, −),
           --ritm sigur (vitezele robotului dinainte de M15),
           --cutremur 2 (replică mai puternică), --localizare proprie (robotul merge după poziția calculată de el)

La final, traseul (timp, mod, poziție, spațiu liber, comenzi) e salvat în logs/trace_mission/<data_ora>.csv.
"""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

LOGS = "logs/rsl_rl"
parser = argparse.ArgumentParser(description="Misiunea TRACE în clădirea prăbușită.")
parser.add_argument("--multimode", default="auto", help="politica de mers (implicit: cel mai nou antrenament complet)")
parser.add_argument("--standup", default="auto", help="politica de ridicare (implicit: cel mai nou antrenament complet)")
parser.add_argument("--crawl", default="auto", help="politica de târâre (implicit: cel mai nou antrenament complet)")
parser.add_argument(
    "--quad", choices=["ciclu", "politica"], default="ciclu",
    help="mersul în patru labe: ciclu = coborâre și ciclu calculate; politica = rețeaua Crawl",
)
parser.add_argument("--no_real_time", action="store_true", help="nu încetini simularea la timp real")
parser.add_argument(
    "--scene", choices=["cartier", "coridor"], default="cartier",
    help="cartier = blocul prăbușit într-un cartier din București; coridor = scena simplă de test",
)
parser.add_argument(
    "--decor", choices=["realist", "simplu"], default="realist",
    help="realist = texturi, moloz, mobilă și oameni (modele NVIDIA); simplu = piese colorate, mai ușor pentru placa video",
)
parser.add_argument(
    "--free_camera", action="store_true", help="pornește cu camera liberă (tasta C comută oricând urmărirea)"
)
parser.add_argument(
    "--quad_below", type=float, default=1.0,
    help="spațiul liber [m] sub care robotul trece în patru labe (între acesta și 1.45 m merge ghemuit)",
)
parser.add_argument("--max_time", type=float, default=540.0, help="durata maximă a misiunii [s]")
parser.add_argument("--fara_pov", action="store_true", help="fără fereastra cu camera robotului (mai ușor pentru placa video)")
parser.add_argument("--fara_sunet", action="store_true", help="fără voce și sunete")
parser.add_argument("--fara_salvatori", action="store_true", help="misiunea se oprește la raport, fără intrarea salvatorilor")
parser.add_argument("--lumina", type=float, default=1.0, help="lumina din interior: 1 = normală, 2 = dublă, 0 = doar lanterna")
parser.add_argument("--ritm", choices=("rapid", "sigur"), default="rapid", help="viteza robotului: sigur = cea dinainte de M15")
parser.add_argument("--fara_web", action="store_true", help="fără harta live și comenzile vocale din browser")
parser.add_argument("--fara_drona", action="store_true", help="fără drona de la început")
parser.add_argument("--fara_replica", action="store_true", help="fără replica seismică automată din a doua cameră (tasta R o pornește oricum)")
parser.add_argument("--fara_bord", action="store_true", help="fără modelele de la bord: tălpi, motoare, baterie, localizare, vibrații")
parser.add_argument("--fara_obstacole", action="store_true", help="robotul nu mai ocolește cărămizile de pe jos (comparație)")
parser.add_argument("--rapoarte", default=r"D:\rapoartetrace", help="dosarul în care se salvează raportul PDF")
parser.add_argument("--cutremur", type=float, default=1.0, help="cât de tare mișcă replica podeaua: 1 = ~0.1 g, 0 = doar imaginea se zguduie")
parser.add_argument("--localizare", choices=("simulare", "proprie"), default="simulare",
                    help="proprie = robotul merge după poziția calculată de el (IMU, encodere, pereții scanați), nu după cea din simulare")
parser.add_argument("--fara_praf", action="store_true", help="fără ceața de praf de după replică (mai ușor pentru placa video)")
parser.add_argument("--calitate", choices=("auto", "maxima"), default="auto", help="auto = dacă placa video nu ține pasul, scade singur detaliile")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # pachetul `sar`
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from sar.mission import commands  # noqa: E402
from sar.mission.compare import Exposure, section as compare_section, summary  # noqa: E402
from sar.mission.pdf import PdfReport  # noqa: E402
from sar.mission.report import build as build_report, equipment  # noqa: E402
from sar.perception.hazards import HAZARDS, ROOMS, Detector, HazardField  # noqa: E402
from sar.mission.risk import RouteSurvey, assess  # noqa: E402
from sar.navigation.scan_match import Frames, OwnSensors, ScanMatcher  # noqa: E402
from sar.perception.radio_link import SLAB, RadioLink  # noqa: E402
from trace_isaac.getup import GetUp  # noqa: E402
from trace_isaac.quad_gait import QuadGait  # noqa: E402
import trace_isaac.tasks  # noqa: E402, F401  (înregistrează TRACE-G1-Mission)
from trace_isaac.tasks.mission.audio import Audio, place  # noqa: E402
from trace_isaac.tasks.mission.viewer import MissionViewer  # noqa: E402
from trace_isaac.tasks.multimode.mdp import ground_height  # noqa: E402


def scene_meshes(scene: str):
    """Geometria blocului (coordonate de lume) și mărimea podelei, pentru camera și secțiunea vizuală."""
    from trace_isaac.tasks.mission.mission_env_cfg import CORRIDOR, SITE  # noqa: PLC0415

    if scene == "cartier":
        from trace_isaac.tasks.mission.site import site_meshes  # noqa: PLC0415

        return site_meshes(SITE), (SITE.size[0] + 2.0, SITE.size[1] + 2.0)
    from trace_isaac.tasks.mission.building import collapsed_building_terrain  # noqa: PLC0415

    meshes, _ = collapsed_building_terrain(0.0, CORRIDOR)
    for m in meshes[1:]:
        m.apply_translation((-CORRIDOR.size[0] / 2, -CORRIDOR.size[1] / 2, 0.0))
    return meshes[1:], (CORRIDOR.size[0] + 2.0, CORRIDOR.size[1] + 2.0)

# praguri ale automatului (aceleași ca în planificatorul TRACE)
CRAWL_BELOW = args_cli.quad_below  # spațiu liber [m] sub care robotul trece în patru labe
CROUCH_BELOW = 1.45  # spațiu liber [m] sub care merge ghemuit (și sub care nu are loc să se ridice în picioare)
OPEN_ABOVE = 1.60  # spațiu liber [m] considerat „cer liber”
OPEN_TIME = 2.0  # [s] de cer liber înainte de ridicare
STAND_HEIGHT, STAND_UPRIGHT, STAND_TIME = 0.62, 0.95, 1.0
FALL_HEIGHT, FALL_TIME = 0.40, 0.5
GOAL_RADIUS = 1.3
CRAWL_SETTLE = 2.0  # [s] la intrarea în târâre: comandă mică (0.1 m/s), robotul coboară în patru labe
STOP_TIME = 1.0  # [s] oprire în picioare în fața plăcii, înainte de târâre
BAD_TIME = 1.5  # [s] răsturnat (pe spate / șezând) în patru labe -> ridicare, dacă are loc
BLEND_TIME = 0.6  # [s] la trecerea spre mers sau ridicare, acțiunile trec treptat de la vechea politică la cea nouă
STOP_SPEED = 0.15  # [m/s] înainte de patru labe robotul trebuie să fie aproape oprit
STOP_MAX = 2.0  # [s] dar nu așteaptă mai mult de atât (la comanda 0, mersul ghemuit încă alunecă înainte)
STUCK_TIME = 4.0  # [s] în patru labe, fără deplasare: robotul e blocat
CRAWL_MIN_VX = 0.1  # [m/s] în patru labe comanda nu coboară la 0: la 0 politica stă pe loc și nu se mai întoarce
FAST = args_cli.ritm == "rapid"
V_WALK, V_CROUCH = (0.75, 0.5) if FAST else (0.6, 0.35)  # [m/s] comanda în picioare și ghemuit (antrenat: 0–0.8)
QUAD_TEMPO = (1.3, 1.3, 1.15) if FAST else (1.0, 1.0, 1.0)  # coborârea, pașii și ridicarea calculate (verificat în MuJoCo)
QUAD_VX, QUAD_WZ = 0.33 * QUAD_TEMPO[1], 0.4  # [m/s], [rad/s] comanda maximă a ciclului calculat
FEET_SPLIT = 0.06  # [m] coboară doar când tălpile sunt aproape paralele (altfel se răsucește și cade)
FEET_MAX = 5.0  # [s] cât așteaptă cel mult momentul acesta în fața plăcii
TIP_CHEST, TIP_TIME = 0.4, 0.4  # ciclul: pieptul nu mai e spre sol de TIP_TIME s -> politica Crawl îl redresează
UP_CHEST, UP_TIME = 0.85, 1.0  # redresat: din nou în patru labe de UP_TIME s -> reia ciclul
RISE_STAND = 0.3  # [s] ridicarea calculată: drept atâta timp la final -> mersul preia echilibrul
RISE_LATE = 1.5  # [s] s-a terminat traiectoria și tot nu e în picioare -> politica StandUp
RISE_TIMEOUT = 5.0  # [s] dacă nu reușește să se ridice și tavanul e jos, revine în patru labe


SEARCH_X = 0.9  # [m, în lume] de aici începe căutarea: robotul a trecut de placa joasă și e în prima cameră
SENSE_DT = 0.5  # [s] între două cadre termice
HEAD = (0.06, 0.0, 0.43)  # [m] camera, față de trunchi
HAZARD_DT = 0.2  # [s] între două măsurători de gaz, CO și radiații
SURVEY_DT = 0.25  # [s] între două măsurători ale tavanului pentru evaluarea clădirii
RADIO_WAIT = 1.0  # [s] de la trimiterea raportului până pornesc salvatorii
TILT, TILT_TIME = 0.965, 0.8  # înclinat peste ~22° în mers: se oprește atâtea secunde, ca să își recapete echilibrul
PUSH = (1.9, 2.5)  # [m/s], [rad/s] cât de tare îl dărâmă tasta P
GETUP_TRIES = 2  # de câte ori reia ridicarea calculată înainte să lase politica StandUp
SHOCK_IN = 1.3  # [m] cât intră în camera a doua până vine replica
WEB_DT = 0.2  # [s] între două stări trimise paginii web
MODES = {"MERS": "Merge", "GHEMUIT": "Merge ghemuit", "PATRU_LABE": "În patru labe", "RIDICARE": "Se ridică", "GASIT": "Așteaptă salvatorii"}
BRACE = 0.64  # [m] înălțimea bazinului cât ține zguduitura: cu genunchii îndoiți se clatină mai puțin
RADIO_DT = 0.2  # [s] între două măsurători ale legăturii radio
LAG, PAUSE = 1.1, 2  # de câte ori mai lent decât timpul real e prea lent; câte măsurători de 5 s așteaptă după o ajustare
CREAK = (18.0, 40.0)  # [s] pauza dintre două trosnete ale clădirii


class Body:
    """Ce poate face robotul lângă victimă (vezi `care.py`): vorbește, lasă pachetul, se ghemuiește."""

    def __init__(self, audio: Audio, sensors, drops, torso_id: int):
        self.audio, self.sensors, self.drops, self.torso_id = audio, sensors, drops, torso_id
        self.height = None
        self.pose = (0.0, 0.0, 0.0)
        self.falling: dict[str, float | None] = {}  # piesa lăsată -> momentul din simulare
        self.landed = lambda p: None  # anunță unde s-a oprit piesa lăsată

    def say(self, name: str, where=None) -> float:
        """Întoarce durata replicii în timpul simulării; `where` = cine vorbește, dacă nu robotul."""
        vol, pan = (1.0, 0.0) if where is None else place(where, self.pose, self.pose[2])
        self.audio.say(name, vol, pan)
        return self.audio.length(name) + 0.3

    def sound(self, name: str, where, volume: float = 1.0):
        vol, pan = place(where, self.pose, self.pose[2])
        self.audio.play(name, volume * vol, pan)

    def breath(self, rate: float, seconds: float, where, volume: float):
        vol, pan = place(where, self.pose, self.pose[2])
        self.audio.breathing(rate, seconds, volume * vol, pan)

    def release(self, what: str, xy, heading: float):
        self.audio.play("zavor")
        if self.drops is not None:
            try:
                self.drops.release(what, self.torso_id, heading)
                self.falling[what] = None
            except Exception as e:  # noqa: BLE001  (misiunea continuă și fără piesa lăsată)
                print(f"[TRACE] nu am putut lăsa: {what} ({type(e).__name__}: {e})")

    def settle(self, t: float):
        """După ce piesa lăsată s-a oprit, camera robotului o vede ca pe orice obstacol."""
        from trace_isaac.tasks.mission.uniform import Drops  # noqa: PLC0415

        for what, since in list(self.falling.items()):
            if since is None:
                self.falling[what] = t
            elif t - since > 1.5:
                del self.falling[what]
                p = self.drops.position(what)
                self.landed(p)
                self.sensors.add_box(Drops.ITEMS[what][2], p)
                print(f"[TRACE] t={t:6.2f} s  {what} pe jos la ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")


def clearance_ahead(viewer, x: float, y: float, direction: float, reach: float = 1.6) -> float:
    """Cea mai joasă placă deasupra robotului și până la `reach` (1.6 m) în față (trei linii: centru și ±0.3 m lateral)."""
    c, sn = math.cos(direction), math.sin(direction)
    best = math.inf
    for d in (0.0, 0.4, 0.8, 1.2, 1.6):
        if d > reach:
            break
        for lat in (-0.3, 0.0, 0.3):
            best = min(best, viewer.ceiling_at(x + d * c - lat * sn, y + d * sn + lat * c))
    return best


def latest_policy(experiment: str, min_iteration: int = 1000) -> str:
    """Cel mai nou antrenament al experimentului care are un model de cel puțin `min_iteration` iterații
    și politica exportată (exported/policy.pt, scrisă de `play`). Antrenamentele pornite din greșeală
    și oprite repede (doar model_0.pt) sunt ignorate."""
    root = os.path.join(LOGS, experiment)
    runs = sorted(os.listdir(root), reverse=True) if os.path.isdir(root) else []
    for run in runs:
        d = os.path.join(root, run)
        iters = [int(f[6:-3]) for f in os.listdir(d) if f.startswith("model_") and f.endswith(".pt") and f[6:-3].isdigit()]
        pol = os.path.join(d, "exported", "policy.pt")
        if iters and max(iters) >= min_iteration and os.path.isfile(pol):
            return pol
    raise FileNotFoundError(f"Niciun antrenament complet cu politică exportată în {root} (rulează `play` pentru el).")


def load_policy(path: str, device: str, experiment: str):
    if path == "auto":
        path = latest_policy(experiment)
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Nu găsesc politica: {path}\n(rulează întâi `play` pentru task-ul respectiv, care o exportă)")
    print(f"[TRACE] politică: {path}")
    return torch.jit.load(path, map_location=device)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def main():
    task = "TRACE-G1-Mission" if args_cli.scene == "cartier" else "TRACE-G1-Mission-Corridor"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=1, overrides=hydra_overrides)
    # camera o controlează scriptul (MissionViewer); pornește de sus, peste scenă
    from isaaclab.envs import ViewerCfg

    eye, lookat = env_cfg.free_camera
    env_cfg.viewer = ViewerCfg(eye=eye, lookat=lookat, origin_type="world")
    # decorul realist există doar pentru cartier și se adaugă după pornirea fizicii (în MissionViewer)
    site_cfg = None
    if args_cli.scene == "cartier":
        from trace_isaac.tasks.mission.mission_env_cfg import SITE

        site_cfg = SITE if args_cli.decor == "realist" else None
    search = args_cli.scene == "cartier"  # căutare; în coridorul simplu ținta rămâne cunoscută
    for name in list(vars(env_cfg.rewards)) if getattr(env_cfg, "rewards", None) is not None else ():
        setattr(env_cfg.rewards, name, None)  # recompensele sunt pentru antrenament; aici doar ar consuma timp la fiecare pas
    with launch_simulation(env_cfg, args_cli):
        env = instantiate(env_cfg)
        dev = env.device
        policies = {
            "multimode": load_policy(args_cli.multimode, dev, "trace_g1_multimode"),
            "standup": load_policy(args_cli.standup, dev, "trace_g1_standup"),
            "crawl": load_policy(args_cli.crawl, dev, "trace_g1_crawl"),
        }
        robot = env.scene["robot"]
        vel_cmd = env.command_manager.get_term("base_velocity")
        torso_id = robot.find_bodies("torso_link")[0][0]
        feet_id = [robot.find_bodies(f"{s}_ankle_roll_link")[0][0] for s in ("left", "right")]
        print(f"[TRACE] robot: {robot.num_joints} articulații, acțiuni: {env.action_manager.total_action_dim}")

        # ciclul de patru labe dă ținte de articulații; acțiunea mediului = (țintă - poziția implicită) / scară
        gait = QuadGait(list(robot.joint_names), tempo=QUAD_TEMPO)
        getup = GetUp(list(robot.joint_names))
        act_term = env.action_manager.get_term("joint_pos")
        act_scale = float(act_term.cfg.scale)
        q_def = robot.data.default_joint_pos.torch[0]
        if list(act_term._joint_names) != list(robot.joint_names):  # noqa: SLF001
            raise RuntimeError("Ordinea articulațiilor din acțiune diferă de cea a robotului.")

        obs, _ = env.reset()
        viewer = MissionViewer(env, *scene_meshes(args_cli.scene), follow=not args_cli.free_camera,
                               site_cfg=site_cfg, city_cfg=env_cfg.scene.city.spawn if site_cfg else None,
                               pov=not args_cli.fara_pov, thermal=search, rescuers=not args_cli.fara_salvatori,
                               light=max(args_cli.lumina, 0.0))
        for name, pol in policies.items():  # verificare de dimensiuni înainte de start
            try:
                with torch.inference_mode():
                    pol(obs[name])
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"Politica `{name}` nu acceptă observațiile ({obs[name].shape[1]} valori): {e}")
        print("[TRACE] toate cele trei politici acceptă observațiile; pornesc misiunea.")
        # la fiecare pas lucrează o singură rețea: observațiile se calculează doar pentru ea, chiar înainte să decidă
        observe = env.observation_manager.compute_group
        env.observation_manager.compute = lambda update_history=False: {}

        if site_cfg is not None:
            robot_pos = robot.data.root_pos_w.torch[0].tolist()
            yaw0 = robot.data.heading_w.torch[0].item()
            head0 = (robot_pos[0] + 0.16 * math.cos(yaw0), robot_pos[1] + 0.16 * math.sin(yaw0), robot_pos[2] + 0.45)
            viewer.update(tuple(robot_pos), yaw0, head0)  # camerele sunt deja la robot
            try:
                viewer.wait_loaded()
            except Exception as e:  # noqa: BLE001  (așteptarea nu trebuie să oprească misiunea)
                print(f"[TRACE] nu pot aștepta încărcarea ({type(e).__name__}: {e}); pornesc misiunea")

        origin = env.scene.env_origins[0]
        goal = origin + torch.tensor(env_cfg.victim_offset, device=dev)
        corridor_y = origin[1].item()
        sensors = brain = survey = drops = body = detector = ground = bricks = onboard = None
        shaker = haze = radio_link = matcher = None
        frames = Frames()  # locul adevărat și cel în care se crede robotul; aceleași, dacă nu e `--localizare proprie`
        audio = Audio(enabled=not args_cli.fara_sunet and not args_cli.no_real_time)
        height_cmd = env.command_manager.get_term("base_height")
        h_nominal = height_cmd.cfg.nominal_height
        if search:
            from trace_isaac.tasks.mission.mission_env_cfg import SITE as SITE_CFG
            from trace_isaac.tasks.mission.search import FAR, SearchBrain, SensorHead

            sensors = SensorHead(SITE_CFG)
            survey = RouteSurvey(sensors.dome, FAR)
            detector = Detector(HazardField(SITE_CFG))
            try:
                from trace_isaac.tasks.mission.uniform import Drops  # noqa: PLC0415

                drops = Drops(env, viewer.stage)
            except Exception as e:  # noqa: BLE001  (fără pachet misiunea continuă)
                print(f"[TRACE] pachetul de ajutor nu e disponibil ({type(e).__name__}: {e})")
            body = Body(audio, sensors, drops, torso_id)
            from trace_isaac.tasks.mission import debris  # noqa: PLC0415

            try:
                bricks = debris.Bricks(env.scene, sensors)
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] cărămizile libere nu sunt disponibile ({type(e).__name__}: {e})")
            ground = debris.Ground()
            if not args_cli.fara_bord:
                try:
                    from trace_isaac.tasks.mission.onboard import CLEAR_AIR, COLUMNS, Onboard, pictures  # noqa: PLC0415
                    from trace_isaac.tasks.mission.search import AIR  # noqa: PLC0415

                    p0 = robot.data.root_pos_w.torch[0].tolist()
                    onboard = Onboard(env, sensors, detector, (p0[0], p0[1], robot.data.heading_w.torch[0].item()), AIR)
                    body.landed = onboard.place_node
                except Exception as e:  # noqa: BLE001
                    print(f"[TRACE] senzorii de la bord nu sunt disponibili ({type(e).__name__}: {e})")
            # singurul lucru știut dinainte: intrarea. Până la căutare merge pe axa ei, cu ținta în prima cameră
            goal = torch.tensor([SEARCH_X + 1.3, corridor_y, 0.0], device=dev)
        dt = env.step_dt
        goal_x, goal_y = goal[0].item(), goal[1].item()
        x_org, y_org = origin[0].item(), origin[1].item()

        # --- harta live din browser, drona, replica seismică; fără oricare dintre ele misiunea continuă
        mission_start = datetime.now()  # numărul misiunii, același în interfața web și în raport
        web = None
        if search and not args_cli.fara_web:
            try:
                import webbrowser  # noqa: PLC0415

                from trace_isaac.tasks.mission.web import WebMap  # noqa: PLC0415

                web = WebMap()
                web.set(numar=mission_start.strftime("TRACE-%Y%m%d-%H%M"), inceput=mission_start.strftime("%d.%m.%Y, %H:%M"))
                print(f"[TRACE] interfața web și comenzile vocale: {web.url}  (Chrome sau Edge)")
                if not args_cli.no_real_time:
                    webbrowser.open(web.url)
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] harta live nu s-a putut porni ({type(e).__name__}: {e})")
        if search:
            try:
                from trace_isaac.tasks.mission.aftershock import PEAK, TIME as SHAKE_TIME, Aftershock, Shaker, strength  # noqa: PLC0415

                viewer.shock = Aftershock(viewer.stage, (SITE_CFG.room_x, SITE_CFG.room2_x), SITE_CFG.room_half_width, SITE_CFG.room_height)
                loose = [env.scene[n] for n in ("kit", "beacon")] + (bricks.assets if bricks is not None else [])
                shaker = Shaker(robot, loose, PEAK * max(args_cli.cutremur, 0.0))
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] replica seismică nu e disponibilă ({type(e).__name__}: {e})")
            if viewer.shock is not None and onboard is not None and not args_cli.fara_praf:
                try:
                    from trace_isaac.tasks.mission.haze import Haze  # noqa: PLC0415

                    haze = Haze(viewer.stage, SITE_CFG.room_half_width, SITE_CFG.room_height)
                except Exception as e:  # noqa: BLE001
                    print(f"[TRACE] praful nu e disponibil ({type(e).__name__}: {e})")
            radio_link = RadioLink((SITE_CFG.start_x - 4.0, 0.0, 2.2))
            if args_cli.localizare == "proprie" and onboard is not None:
                matcher = ScanMatcher()
                print("[TRACE] localizare proprie: robotul merge după IMU, encodere și pereții scanați, nu după poziția din simulare")
        if search and not args_cli.fara_drona:
            try:
                from trace_isaac.tasks.mission.drone import SHOT, Drone  # noqa: PLC0415

                viewer.drone = Drone(viewer.stage, (origin[0].item() + 1.2, corridor_y + 1.6), viewer.boxes, sensors._cast)  # noqa: SLF001
                if not args_cli.free_camera:
                    viewer.show("drona")
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] drona nu e disponibilă ({type(e).__name__}: {e})")

        state, t, t_state, t_open, t_stand, t_fall = "MERS", 0.0, 0.0, 0.0, 0.0, 0.0
        t_print, t_bad, t_stop, t_stuck, t_low, vx, wz = -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        events = [(0.0, "MERS", "start")]
        rows = []
        cur_policy, a_hold, a_last, t_blend = "multimode", None, None, BLEND_TIME
        out_dir = os.path.abspath(os.path.join("logs", "trace_mission"))
        os.makedirs(out_dir, exist_ok=True)
        pdf = PdfReport(args_cli.rapoarte, out_dir, mission_start)
        out = os.path.join(out_dir, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".csv")
        quad_out = out[:-4] + "_patru_labe.npz"

        def save_quad():
            np.savez_compressed(quad_out, log=np.array(quad_log), names=np.array(robot.joint_names))

        photos = frame = None
        if search:
            from trace_isaac.tasks.mission.photos import Photos  # noqa: PLC0415

            photos = Photos(out[:-4] + "_foto", viewer.robot_view)

        quad_log = []  # toate datele din patru labe, pentru reproducerea căderilor în MuJoCo
        getting, falls = "", 0  # ridicarea după cădere: „jos” (se întoarce, vine în patru labe), „asezare”, apoi `rising`
        drone_info, roof_above, shock_x, under_weak, broken = None, None, -99.0, False, set()
        paused, t_tilt, shock_info, t_shock, roof = False, -9.0, None, None, None
        t_quake = None  # când vine zguduitura puternică
        t_web, robot_dose, men_dose, report_path = -9.0, None, [], None
        rising = False  # ridicare pe traiectoria calculată (nu cu politica StandUp)
        quad_mode, t_tip = "politica", 0.0  # „ciclu” sau „politica” (redresare), doar în PATRU_LABE

        def quad_start():
            """Pornește ciclul de la ultimele ținte trimise motoarelor."""
            nonlocal quad_mode, t_tip
            gait.start(target_now(), already_low=h < 0.5 and chest > 0.7)
            quad_mode, t_tip = "ciclu", 0.0

        def quad_right():
            """Răsturnat: se întoarce la loc pe traiectoria calculată."""
            nonlocal quad_mode, t_tip
            getup.start(target_now())
            quad_mode, t_tip = "intoarcere", 0.0

        def target_now() -> np.ndarray:
            """Ultimele ținte trimise motoarelor [rad]."""
            q_now = q_def if a_last is None else q_def + act_scale * a_last[0]
            return q_now.cpu().numpy().astype(np.float64)

        def note(msg: str):
            """Un rând în jurnalul din browser."""
            if web is not None:
                web.tell(t, msg[0].upper() + msg[1:])

        def tell(msg: str):
            note(msg)
            print(f"[TRACE] t={t:6.2f} s  CĂUTARE: {msg}")
            events.append((t, state, msg))
            if viewer.robot_view is not None:
                viewer.robot_view.message(msg)

        def aim(at) -> tuple[float, float]:
            """Punctul spre care merge: 2 m în față pe axa coridorului, apoi ținta; la căutare, drumul planificat."""
            if brain is not None:
                a = brain.aim(at[:2])
                return float(a[0]), float(a[1])
            if ground is not None and not args_cli.fara_obstacole:
                a = ground.aim(at[0], debris.LOOK)
                if a is not None:
                    return a
            x = min(at[0] + 2.0, goal_x)
            return x, corridor_y if x < goal_x else goal_y

        t_sense, t_turn, yaw_turn = -9.0, 0.0, 0.0
        t_survey, t_report, t_creak, route, t_hazard = -9.0, None, 30.0, [], -9.0
        radio, arrived, rescued = False, False, False
        foot_low, t_ground = [True, True], -99.0
        rng = np.random.default_rng()

        def ambient():
            """Sunetele de fond: vântul în curte, trosnete rare în clădire, pașii robotului."""
            nonlocal t_creak
            for k in range(2):  # o talpă care coboară la sol = un pas
                low = feet[k][2] < (0.055 if foot_low[k] else 0.045)
                if low and not foot_low[k] and speed > 0.08:
                    audio.play("pas", 0.16, 0.25 if k else -0.25)
                foot_low[k] = low
            if t > t_creak and px > 7.0:
                t_creak = t + rng.uniform(*CREAK)
                audio.play(f"trosnet_{rng.integers(1, 3)}", rng.uniform(0.10, 0.22), rng.uniform(-0.8, 0.8))

        def journal() -> list[tuple[float, str]]:
            """Evenimentele misiunii, pentru raport; la schimbarea modului de mers se spune și noul mod."""
            names = {"GHEMUIT": "merge ghemuit", "PATRU_LABE": "coboară în patru labe", "RIDICARE": "se ridică", "MERS": "pornește la mers"}
            out, last = [(0.0, "start")], "MERS"
            for when, mode, msg in events[1:]:
                if mode != last and mode in names:
                    msg = f"{names[mode]} ({msg})"
                if mode != "GASIT" and " pe jos la " not in msg:  # obstacolele au rândul lor în rezumat
                    out.append((when, msg))
                last = mode
            return out

        def make_report():
            """Raportul pentru salvatori: starea victimelor, drumul și riscul pe zone. JSON și pagină HTML."""
            found = brain.report()
            risk = assess(survey.zones(brain.doorways()), brain.stability, detector, shock_info, drone_info)
            exits = brain.rescue_paths(brain.entry, pose)
            risk["obstacole"] = [{k: v for k, v in f.items() if k != "celule"} for f in ground.found]
            print("[TRACE] raport pentru salvatori (x, y în metri, față de centrul blocului):")
            for r in found:
                more = ""
                if r["tip"].startswith("victima"):
                    more = f"  {(r.get('prioritate') or '?').upper()}: {r.get('motiv', '')}"
                print(f"   {r['tip']:12s} ({r['x']:5.2f}, {r['y']:5.2f})  {r['temperatura']:4.1f} °C{more}")
            print(f"[TRACE] riscul pentru salvatori: {risk['risc_general'].upper()}")
            for i, z in enumerate(risk["zone"], 1):
                size = "" if z["inaltime"] is None else f", {z['inaltime']:.2f} m înălțime"
                print(f"   zona {i} {z['nume']}{size}: {z['risc']}" + (f" ({'; '.join(z['motive'])})" if z["motive"] else ""))
            print(f"   {risk['nota']}")
            base = out[:-4] + "_raport"
            with open(base + ".json", "w", encoding="utf-8") as f:
                json.dump({"surse": found, "evaluare": risk, "drumuri": [
                    {"victima": e["victima"], "prioritate": e["prioritate"], "drum": np.round(e["drum"], 2).tolist()} for e in exits]},
                    f, ensure_ascii=False, indent=1, default=float)
            with open(base + ".html", "w", encoding="utf-8") as f:
                f.write(build_report(mission_start, risk, found, route, brain.grid(), exits, t, photos.collect(),
                                     journal()))
            pdf.make(base + ".html")
            if web is not None:
                web.report = base + ".html"
                web.set(pdf=os.path.join(pdf.wanted, pdf.name + ".pdf"), evaluare=[{"nume": z["nume"], "risc": z["risc"], "motive": z["motive"]} for z in risk["zone"]],
                        risc=risk["risc_general"])
            return exits, base + ".html"

        def snapshot() -> np.ndarray:
            """Tot ce citește misiunea din fizică la un pas, adus de pe placa video dintr-o singură mișcare."""
            d = robot.data
            parts = (d.root_pos_w.torch[0], d.projected_gravity_b.torch[0], d.heading_w.torch[:1], d.body_pos_w.torch[0, torso_id],
                     math_utils.matrix_from_quat(d.body_quat_w.torch[0, torso_id]), d.root_lin_vel_w.torch[0], d.root_ang_vel_b.torch[0],
                     d.body_pos_w.torch[0][feet_id], ground_height(env)[:1])
            return torch.cat([p.reshape(-1).to(q_def.dtype) for p in parts]).cpu().numpy().astype(float)

        def switch(new: str, why: str):
            nonlocal asked, rising, getting, falls, state, t_state, t_open, t_stand, t_fall, t_bad, t_stop, t_stuck, t_low
            print(f"[TRACE] t={t:6.2f} s  {state} -> {new}  ({why})")
            events.append((t, new, why))
            note(f"{MODES[new]}: {why}")
            # din patru labe se ridică pe traiectoria calculată; după o cădere, cu politica StandUp
            rising = new == "RIDICARE" and state == "PATRU_LABE" and args_cli.quad == "ciclu" and (
                quad_mode == "ciclu" and not gait.settling and chest > 0.7 and h < 0.5
            )
            if rising:
                gait.start_rise()
            if new == "RIDICARE":
                getting = "" if rising or args_cli.quad != "ciclu" else "jos"
                falls = 0
                if getting:
                    getup.start(target_now())
                    if search:
                        audio.say("r_cazut")
                print(f"[TRACE] ridicare: {'traiectoria calculată' if rising or getting else 'politica StandUp'}")
            if new == "PATRU_LABE" and args_cli.quad == "ciclu":
                if h < 0.45 and chest < 0.9:  # căzut sub placă: întâi se întoarce pe burtă și își aduce genunchii
                    quad_right()
                else:
                    quad_start()
            if new == "PATRU_LABE" and search and state != "RIDICARE":
                audio.say("r_cobor")
            if new == "RIDICARE" and state == "PATRU_LABE" and search and brain is None and not asked:
                asked = True  # strigă cât se ridică; în cameră doar ascultă
                audio.say("r_asculta")
            state, t_state, t_open, t_stand, t_fall, t_bad, t_stop, t_stuck, t_low = new, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        if search:
            audio.play("vant", 0.22, loop=True)
            audio.play("sirena", 0.10, -0.6)
            audio.say("r_start")
            if viewer.drone is not None:
                audio.play("drona", 0.3, 0.3)
        windy, asked = search, False
        if detector is not None:
            robot_dose = Exposure(detector.field)

        def ceiling() -> float | None:
            """Înălțimea tavanului de deasupra [m], mediana mai multor măsurători."""
            r = np.stack([sensors.overhead(head)[survey.steep] for _ in range(20)])
            r = r[r < survey.far - 0.05]
            return float(np.median(r) + head[2]) if len(r) else None

        def hear():
            """Direcția sunetului, în reperul robotului."""
            a = sensors.listen(head, here[2])
            return None if a is None else (wrap(a[0] + frames.turn), a[1])

        def quake():
            """Replica: dacă pe placă e un accelerometru, întâi ajunge la el unda slabă."""
            nonlocal t_quake
            if t_quake is not None or viewer.shock is None or viewer.shock.active or state == "GASIT":
                return
            t_quake = t + (onboard.quake() if onboard is not None and "senzorii de la bord" not in broken else 0.0)

        def sense_body():
            """Tălpi, motoare, baterie, localizare, distanță, vibrații."""
            shake_t = viewer.shock.t if viewer.shock is not None else None
            onboard.ground = shaker.acc if shaker is not None else onboard.ground
            onboard.step(dt, here, head, 0.0 if shake_t is None else strength(shake_t), here[0] > SITE_CFG.crouch_x[0])
            for text, sound in onboard.news:
                tell(text)
                if sound:
                    audio.say(sound)
            onboard.news.clear()

        def shock():
            """Pornește replica seismică."""
            nonlocal shock_info, t_shock, roof, roof_above, shock_x
            if viewer.shock is None or viewer.shock.active or state == "GASIT":
                return
            roof = ceiling() if state == "MERS" else None
            people = [(p[0], p[1], 0.9) for p in (SITE_CFG.victim_pos, SITE_CFG.victim2_pos)]
            viewer.shock.start(here[0], here[1], [(here[0], here[1], 0.5), *people])
            if haze is not None:
                from trace_isaac.tasks.mission.onboard import DUST  # noqa: PLC0415

                room = min((SITE_CFG.room_x, SITE_CFG.room2_x), key=lambda r: max(r[0] - here[0], here[0] - r[1], 0.0))
                guard("praful", haze.start, here[0], room, DUST)
            t_shock, shock_x, shock_info = t, pose[0], {"t": round(t, 1), "deplasare_mm": None}
            roof_above = None
            if viewer.drone is not None and viewer.drone.surveyed:
                z = guard("acoperișul", viewer.drone.roof, here[0], here[1])
                roof_above = None if z is None else (here[0], here[1], z)
            audio.play("replica")
            if onboard is not None:
                onboard.shaken(SHAKE_TIME)
            if onboard is None or onboard.lead is None:  # altfel a anunțat deja, la unda slabă
                audio.say("r_replica")
            tell("replică seismică: ies de sub locul slab" if under_weak else "replică seismică: mă opresc")

        def push():
            """Dărâmă robotul, ca să se vadă cum se ridică; doar unde are loc și nu lucrează la o victimă."""
            if state != "MERS" or clear < CROUCH_BELOW or (brain is not None and brain.phase == "AJUTOR"):
                tell("nu îl împing acum: e sub placă, lângă o victimă sau nu merge")
                return
            a = heading + (1.3 if rng.random() < 0.5 else -1.3)  # din lateral, puțin spre față
            v, w = PUSH
            vel = torch.tensor([[v * math.cos(a), v * math.sin(a), 0.0, -w * math.sin(a), w * math.cos(a), 0.0]], device=dev)
            robot.write_root_velocity_to_sim_index(root_velocity=vel.to(q_def.dtype), env_ids=torch.arange(1, device=dev))
            tell("robotul a fost împins")

        def obey(order: dict):
            """O comandă din browser (buton sau voce) ori de la tastatură."""
            nonlocal paused
            what = order.get("buton") if order.get("buton") in commands.BUTTONS else commands.parse(order.get("text", ""))
            if "text" in order:
                note(f"operatorul: „{order['text']}”")
            if what is None:
                audio.say("c_neclar")
            elif what == "stop":
                if state == "GASIT":
                    audio.say("c_da")
                    return
                paused = True
                audio.say("c_stop")
                tell("oprit la comanda operatorului")
            elif what == "continua":
                if paused:
                    tell("continuă la comanda operatorului")
                paused = False
                audio.say("c_continua")
            elif what == "victime":
                n = sum(k["state"] == "victima" for k in brain.tracks) if brain is not None else 0
                audio.say(f"c_victime_{min(n, 2)}")
            elif what == "pericole":
                audio.say(f"c_aer_{max(q.level(float(v)) for q, v in zip(HAZARDS, detector.value))}")
            elif what == "unde":
                audio.say(f"c_unde_{tuple(ROOMS).index(detector.field.room(here[0]))}")
            elif what == "lumina":
                viewer._set_light(viewer.light or 1.0, not viewer.light_on)  # noqa: SLF001
            elif what == "lanterna":
                viewer.lamp.toggle()
            elif what == "replica":
                quake()
            elif what == "impinge":
                push()
            else:
                viewer.show({"camera_robot": "spate", "camera_sus": "sus", "camera_drona": "drona", "camera_salvator": "salvator"}[what])

        def locate():
            """Localizarea proprie: scanarea de acum, așezată peste harta făcută până acum, corectează filtrul."""
            own = (onboard.where.s[0], onboard.where.s[1], onboard.where.s[4])
            frames.set(here, own)
            r = sensors.overhead(head)
            hit = (r < survey.far - 0.05) & (sensors.dome[:, 2] < 0.2)
            seen = frame["points"][frame["range"] < survey.far - 0.1]
            points = matcher.pick(np.vstack([seen.reshape(-1, 3), np.asarray(head) + sensors.dome[hit] * r[hit, None]]), here,
                                  head[2] + float(np.median(r[survey.steep])) - 0.15)
            c, s_ = math.cos(here[2]), math.sin(here[2])
            local = (points - here[:2]) @ np.array([[c, -s_], [s_, c]])
            fix = matcher.match(local, own)
            if fix is not None:
                matcher.fixes += 1
                onboard.where.correct(*fix)
                own = (onboard.where.s[0], onboard.where.s[1], onboard.where.s[4])
            matcher.add(local, own)

        def link():
            """Legătura radio: plăcile dintre robot și centru, drona ca releu, comenzile care așteaptă să treacă."""
            relay = viewer.drone is not None and viewer.drone.job == "releu"
            radio_link.step(RADIO_DT, (here[0], here[1], max(head[2], 0.3)), tuple(viewer.drone.pos) if relay else None, lambda a, b: sensors.walls(a, b, SLAB))
            for msg in radio_link.news:
                tell(msg)
            radio_link.news.clear()
            if onboard is not None:
                onboard.signal = radio_link.dbm

        def adjust():
            """Placa video nu ține pasul: renunță la ce se vede cel mai puțin, pe rând. Fizica și deciziile rămân la fel."""
            k = len(eased)
            if k == 0:
                env.cfg.sim.render_interval = 2 * env.cfg.decimation
                eased.append("desenez 25 de cadre/s în loc de 50")
            elif k == 1:
                import carb.settings  # noqa: PLC0415

                carb.settings.get_settings().set("/rtx/post/dlss/execMode", 0)
                eased.append("DLSS pe Performance")
            elif k == 2 and viewer.robot_view is not None:
                viewer.robot_view.every = 2
                eased.append("camera robotului la jumătate din cadre")
            else:
                return
            print(f"[TRACE] imaginea ținea misiunea în loc (de {paces[-1]:.1f} ori mai lent): {eased[-1]}")

        def guard(name: str, f, *args):
            """Rulează ceva ce ține doar de prezentare; la o eroare îl oprește și misiunea continuă."""
            if name in broken:
                return None
            try:
                return f(*args)
            except Exception as e:  # noqa: BLE001
                broken.add(name)
                print(f"[TRACE] oprit: {name} ({type(e).__name__}: {e}); misiunea continuă")
                return None

        def look_down():
            """Obstacolele de pe jos: le recunoaște, le anunță pe cele din drum și alege pe unde trece."""
            nonlocal t_ground
            if frame is None:
                return
            for item in ground.see(frame, 15.0):
                axis = corridor_y if brain is None else pose[1]
                if item["fel"] == "moloz" or state not in ("MERS", "GHEMUIT", "PATRU_LABE") or abs(item["y"] - axis) > 0.55:
                    continue
                a, b = sorted(item["marime"], reverse=True)
                tell(f"{item['fel']} pe jos la {math.hypot(item['x'] - pose[0], item['y'] - pose[1]):.1f} m "
                     f"({a * 100:.0f} × {b * 100:.0f} cm, înaltă de {item['inaltime'] * 100:.0f} cm)"
                     + ("" if args_cli.fara_obstacole else ": ocolesc"))
                if t - t_ground > 25.0 and not args_cli.fara_obstacole:
                    t_ground = t
                    audio.say("r_obstacol")
            if brain is None:
                ground.plan(pose[0], pose[1], corridor_y, debris.CRAWL if state == "PATRU_LABE" or clear < CRAWL_BELOW else debris.WALK)

        def show_frame(f):
            """Fereastra termică, chenarele și imaginile pentru browser, dacă legătura radio le lasă să treacă."""
            if viewer.robot_view is not None:
                viewer.robot_view.show_thermal(f["img"])
                viewer.robot_view.mark(brain.tracks if brain is not None else [], f,
                                       ground.visible(pose, pose[2]) if ground is not None else (), None if matcher is None else frames.to_true)
            if web is not None and onboard is not None and (radio_link is None or radio_link.frame()):
                web.cadre = json.dumps(pictures(f, survey.far)).encode()

        def map_frame(f):
            if web is not None:
                web.add(f["points"][f["range"] < survey.far - 0.1])

        def publish():
            """Starea pentru pagina web."""
            tracks = brain.tracks if brain is not None else []
            mode = MODES[state]
            if t_shock is not None and viewer.shock.active:
                mode = "Replică seismică: iese de sub locul slab" if under_weak else "Replică seismică: stă pe loc"
            elif paused:
                mode = "Oprit la comandă"
            elif state == "MERS" and brain is not None:
                mode = {"AJUTOR": "Ajută victima", "ASCULTA": "Ascultă", "VERIFICA": "Verifică o sursă caldă"}.get(brain.phase, "Caută victime")
            men = viewer.rescuers.men if viewer.rescuers is not None else []
            if photos is not None:
                web.photos = [f for f in photos.items if f["fisier"]]
            if onboard is not None:
                web.set(bord=onboard.state(t) if "senzorii de la bord" not in broken else None)
            if radio_link is not None:
                web.set(radio=radio_link.state())
            web.set(localizare=None if matcher is None else {"corectii": matcher.fixes, "potrivire": matcher.score})
            web.set(t=t, pov=viewer.robot_view is not None, stare=state,
                    robot=[round(v, 2) for v in pose], mod=mode, zona=detector.field.room(pose[0]).capitalize(),
                    drum=[[round(float(a), 2), round(float(b), 2)] for a, b in route[::2]], vorbeste=time.time() < audio.voice_free + 0.3,
                    pericole=[{"nume": q.name, "text": q.text(float(v)), "plin": round(q.fill(float(v)), 3), "nivel": q.level(float(v))}
                              for q, v in zip(HAZARDS, detector.value)],
                    victime=[{"x": float(k["pos"][0]), "y": float(k["pos"][1]), "nr": k.get("nr", ""), "prioritate": k.get("prioritate"),
                              "preluat": bool(k.get("preluat")), "temperatura": k.get("temp"), "raspunde": k.get("raspunde"),
                              "respiratie": k.get("respiratie"), "motiv": k.get("motiv")} for k in tracks if k["state"] == "victima"],
                    salvatori=[[round(float(v), 2) for v in m.xy] for m in men],
                    slab=drone_info and drone_info["slab"],
                    treaba={"tur": "înconjoară blocul", "acoperis": "verifică acoperișul", "releu": "releu pentru salvatori" if men else "releu pentru robot"}[
                        viewer.drone.job] if viewer.drone is not None else "",
                    drona=None if viewer.drone is None else [round(float(v), 2) for v in viewer.drone.pos])
        wall0 = wall1 = time.time()
        t_pace, paces, calm, eased = 0.0, [], 0, []
        spent, slowest = np.zeros(2), 0.0  # [s] calculele misiunii, Isaac; cel mai lung pas al calculelor
        todo, waiting, through, t_link, here, shaking = [], [], True, -9.0, (0.0, 0.0, 0.0), False
        with torch.inference_mode():
            while env.sim.is_running() and t < args_cli.max_time:
                c0 = time.perf_counter()
                snap = snapshot()
                pos, g_b, heading, chest_at = snap[:3], snap[3:6], float(snap[6]), snap[7:10]
                spin_w, lin_v, ang_b, feet, floor = snap[10:19].reshape(3, 3), snap[19:22], snap[22:25], snap[25:31].reshape(2, 3), float(snap[31])
                x_w, y_w = float(pos[0]), float(pos[1])
                px, py = x_w - x_org, y_w - y_org
                h = float(pos[2]) - floor
                upright = (1.0 - float(g_b[2])) / 2.0
                # direcția „înainte”: bazinul la mers, capul (axa trunchiului) la târâre
                if state == "PATRU_LABE":
                    heading = math.atan2(spin_w[1, 2], spin_w[0, 2])
                head = chest_at + spin_w @ HEAD
                head = (float(head[0]) + 0.1 * math.cos(heading), float(head[1]) + 0.1 * math.sin(heading), max(float(head[2]), 0.2))
                here = pose = (x_w, y_w, heading)  # locul adevărat: senzorii, fizica, imaginea
                if matcher is not None and "senzorii de la bord" not in broken:  # locul în care se crede robotul: harta și drumul lui
                    pose = (float(onboard.where.s[0]), float(onboard.where.s[1]), wrap(float(onboard.where.s[4])))
                frames.set(here, pose)
                # spațiul liber se calculează din geometria scenei, pe direcția spre țintă, nu din scannerul
                # de pe trunchi: în patru labe trunchiul e culcat și scannerul nu mai privește în sus corect
                tx0, ty0 = aim(pose)
                reach = 1.6 if brain is None else math.hypot(tx0 - pose[0], ty0 - pose[1])
                path_dir = math.atan2(ty0 - pose[1], tx0 - pose[0]) - frames.turn
                clear = clearance_ahead(viewer, x_w, y_w, path_dir, reach) - floor
                dist = math.hypot(goal_x - x_w, goal_y - y_w)
                guard("replica", viewer.tremor, dt)
                if viewer.drone is not None:
                    men = viewer.rescuers.men if viewer.rescuers is not None else []
                    cloud = guard("drona", viewer.drone.update, dt, men[0].xy if men else pos[:2])
                    if cloud is not None and web is not None:
                        guard("harta", web.add, cloud, 1)
                    if drone_info is None and viewer.drone.surveyed:
                        weak = viewer.drone.weak
                        drone_info = {"slab": weak}
                        if weak is None:
                            tell("de la dronă: acoperișul e drept deasupra traseului")
                        else:
                            tell(f"de la dronă: acoperiș lăsat cu {weak['adancime']:.1f} m între x = {weak['x0']:.1f} și {weak['x1']:.1f}; nu rămân sub el")
                            audio.say("r_drona")
                    if viewer.mode == "drona" and t < SHOT <= t + dt:  # a arătat blocul: camera revine la robot
                        viewer.show("spate")
                viewer.update((x_w, y_w, float(pos[2])), heading, head, (chest_at, spin_w))
                if haze is not None and (t_shock is not None or haze.fog > 0.0):
                    k = onboard.extinction - CLEAR_AIR if "senzorii de la bord" not in broken else 0.0
                    guard("praful", haze.update, k, dt, viewer.mode in ("drona", "sus", "lateral"), viewer.robot_view)
                if todo:  # calculele grele ale unui cadru se împart pe mai mulți pași, ca imaginea să nu sacadeze
                    guard(*todo.pop(0))
                if sensors is not None and t - t_sense >= SENSE_DT - 1e-6:
                    t_sense = t
                    if bricks is not None:
                        guard("cărămizile", bricks.sync)
                    frame = sensors.look(head, heading)
                    if onboard is not None:
                        frame = onboard.dusty(frame, survey.far)
                    if matcher is not None and pose is not here:
                        guard("localizarea proprie", locate)
                        pose = (float(onboard.where.s[0]), float(onboard.where.s[1]), wrap(float(onboard.where.s[4])))
                        frames.set(here, pose)
                        frame = {**frame, "points": frames.to_own(frame["points"]), "origin": frames.to_own(frame["origin"])}
                    if brain is not None and state == "MERS" and not brain.done:
                        brain.see(frame, pose, t)
                    todo[:] = [("obstacolele", look_down), ("imaginile robotului", show_frame, frame), ("harta", map_frame, frame)]
                if detector is not None and t - t_hazard >= HAZARD_DT - 1e-6:
                    t_hazard = t
                    for q, level, v in detector.step(here[0], here[1], HAZARD_DT):
                        tell(f"{'PERICOL' if level == 2 else 'atenție'}: {q.name.lower()} {q.text(v)}")
                        audio.play("bip", 0.8)
                        if level == 1:
                            audio.say(f"r_{q.key}")
                    if viewer.bars is not None:
                        viewer.bars.show(detector.field.room(here[0]), detector.value, t)
                if survey is not None and t_report is None and t - t_survey >= SURVEY_DT - 1e-6:
                    t_survey = t
                    ranges = sensors.overhead(head)
                    at = frames.to_own(head)
                    survey.add(at, ranges)
                    if web is not None:
                        hit = ranges < survey.far - 0.05
                        guard("harta", web.add, at + sensors.dome[hit] * ranges[hit, None])
                    route.append(pose[:2])
                if photos is not None and t_report is None:
                    photos.route(pose[0], pose[1], t)
                    if brain is not None:
                        photos.sources(brain.tracks, frame, pose[0], pose[1], t)
                # pieptul (axa x a trunchiului) spre sol: ~1 în patru labe, ~0 în picioare sau șezând, <0 pe spate
                chest = -float(spin_w[2, 0])
                speed = math.hypot(lin_v[0], lin_v[1])
                # cât e talpa stângă în fața celei drepte, pe direcția de mers [m]
                fd = feet[0] - feet[1]
                if bricks is not None and bricks.first is not None and state in ("MERS", "GHEMUIT", "PATRU_LABE"):
                    bricks.feet(feet)
                split = float(fd[0] * math.cos(heading) + fd[1] * math.sin(heading))
                if t - t_print >= 1.0:  # un rând pe secundă în consolă, pentru diagnostic
                    t_print = t
                    print(f"[TRACE]   t={t:6.2f} {state:10s} x={px:6.2f} y={py:5.2f} h={h:4.2f} vertical={upright:4.2f} "
                          f"piept_jos={chest:5.2f} liber={min(clear, 9.99):4.2f} v={speed:4.2f} cmd=({vx:4.2f},{wz:5.2f})")

                # --- comenzi de la operator, replica seismică, expunerea
                for what in viewer.orders:
                    guard(f"comanda {what}", obey, {"buton": what})
                viewer.orders.clear()
                if radio_link is not None and t - t_link >= RADIO_DT - 1e-6:
                    t_link = t
                    guard("legătura radio", link)
                    waiting += web.take() if web is not None else []
                    through = not waiting or radio_link.order(RADIO_DT) or "legătura radio" in broken  # o comandă pierdută se retrimite singură
                elif radio_link is None and web is not None:
                    waiting, through = web.take(), True
                if web is not None:
                    for order in waiting if through else ():
                        guard(f"comanda {order.get('buton', 'vocală')}", obey, order)
                    if through:
                        waiting = []
                    if t - t_web >= WEB_DT - 1e-6:
                        t_web = t
                        guard("starea paginii web", publish)
                        if onboard is not None:
                            guard("istoricul senzorilor", web.track, COLUMNS, onboard.row())
                if (brain is not None and not args_cli.fara_replica and shock_x < SITE_CFG.room2_x[0] and state == "MERS" and brain.phase == "CAUTA"
                        and body.height is None and pose[0] > SITE_CFG.room2_x[0] + SHOCK_IN):
                    shock_x = pose[0]
                    guard("replica", quake)
                if t_quake is not None and t >= t_quake - 1e-6:
                    t_quake = None
                    guard("replica", shock)
                weak = drone_info and drone_info["slab"]
                under_weak = bool(weak) and state in ("GHEMUIT", "PATRU_LABE") and weak["x0"] - 0.4 < pose[0] < weak["x1"] + 0.4
                shaking = t_shock is not None and viewer.shock is not None and viewer.shock.active
                if t_shock is not None and not shaking and roof is not None:  # s-a liniștit: măsoară din nou tavanul
                    after = ceiling()
                    if after is not None:
                        moved = abs(after - roof) * 1000
                        shock_info["deplasare_mm"] = round(moved, 1)
                        tell(f"după replică: tavanul s-a mișcat cu {moved:.0f} mm")
                        if moved < 6:
                            audio.say("r_verific")
                    roof = None
                if t_shock is not None and not shaking and roof_above is not None:  # drona măsoară din nou acoperișul
                    x, y, before = roof_above
                    z, roof_above = guard("acoperișul", viewer.drone.roof, x, y), None
                    if z is not None:
                        shock_info["acoperis_mm"] = round(abs(float(np.median(z - before))) * 1000, 1)
                        tell(f"de la dronă: acoperișul s-a mișcat cu {shock_info['acoperis_mm']:.0f} mm")
                        if shock_info["acoperis_mm"] < 20:
                            audio.say("r_drona_ok")
                if onboard is not None:
                    guard("senzorii de la bord", sense_body)
                if robot_dose is not None and t_report is None:
                    robot_dose.add(here[0], here[1], dt)
                if state == "MERS" and upright < TILT and t_state > 1.0:
                    if t - t_tilt > TILT_TIME:
                        print(f"[TRACE] t={t:6.2f} s  dezechilibrat (vertical={upright:.2f}): se oprește")
                    t_tilt = t

                # --- tranziții
                if search and brain is None and state == "MERS" and pose[0] > SEARCH_X:
                    if not FAST:
                        from trace_isaac.tasks.mission import search as search_module  # noqa: PLC0415

                        search_module.WALK, search_module.TURN = 0.4, 0.6
                    brain = SearchBrain((0.2, SITE_CFG.room2_x[1] + 0.1),
                                        (-SITE_CFG.room_half_width - 0.1, SITE_CFG.room_half_width + 0.1), tell,
                                        sensors if matcher is None else OwnSensors(sensors, frames), body, asked)
                    brain.ground = None if args_cli.fara_obstacole else ground
                    tell("am ajuns în camere; ascult")
                if search and brain is not None and brain.done and state == "MERS":
                    switch("GASIT", f"{sum(r['tip'].startswith('victima') for r in brain.report())} victime găsite")
                    exits, report_path = make_report()
                    t_report = t
                    body.say("r_raport")
                    tell("raport trimis; aștept salvatorii" if viewer.rescuers is not None else "raport trimis")
                elif not search and state != "GASIT" and not rising and dist < GOAL_RADIUS:
                    switch("GASIT", f"victimă la {dist:.2f} m")
                elif state in ("MERS", "GHEMUIT"):
                    t_fall = t_fall + dt if (h < FALL_HEIGHT or upright < 0.8) else 0.0
                    t_stop = t_stop + dt if (clear < CRAWL_BELOW and speed < STOP_SPEED) else 0.0
                    t_low = t_low + dt if clear < CRAWL_BELOW else 0.0
                    if t_fall > FALL_TIME:
                        if clear >= CROUCH_BELOW:
                            switch("RIDICARE", "cădere")
                        else:
                            switch("PATRU_LABE", f"cădere sub placă ({clear:.2f} m): se ridică în patru labe")
                    elif (t_stop > STOP_TIME or t_low > STOP_MAX) and (
                        args_cli.quad == "politica" or abs(split) < FEET_SPLIT or t_low > FEET_MAX
                    ):  # s-a oprit în fața plăcii joase, cu tălpile aproape paralele
                        print(f"[TRACE] coborâre: tălpi decalate {split:+.2f} m, viteză {speed:.2f} m/s")
                        switch("PATRU_LABE", f"spațiu liber {clear:.2f} m")
                    elif state == "MERS" and clear < CROUCH_BELOW:
                        switch("GHEMUIT", f"spațiu liber {clear:.2f} m")
                    elif state == "GHEMUIT" and clear >= CROUCH_BELOW + 0.05:
                        switch("MERS", f"spațiu liber {min(clear, 9.99):.2f} m")
                elif state == "PATRU_LABE":
                    t_open = t_open + dt if clear > OPEN_ABOVE else 0.0
                    settle = max(CRAWL_SETTLE, float(gait.ends[-1]) + 1.0) if args_cli.quad == "ciclu" else CRAWL_SETTLE
                    # răsturnat: jos, dar nu cu pieptul spre sol (pe spate sau șezând)
                    bad = t_state > settle and h < 0.45 and chest < 0.3 and quad_mode != "intoarcere"
                    t_bad = t_bad + dt if bad else 0.0
                    t_stuck = t_stuck + dt if (t_state > settle and speed < 0.03 and (under_weak or not (paused or shaking)) and quad_mode != "intoarcere") else 0.0
                    if t_open > OPEN_TIME:
                        switch("RIDICARE", "a ieșit de sub placă")
                    elif t_stuck > STUCK_TIME:
                        if clear >= CROUCH_BELOW:
                            switch("RIDICARE", f"blocat {STUCK_TIME:.0f} s, are loc să se ridice")
                        else:  # sub placă: reia coborârea în patru labe, cu comandă mică înainte
                            print(f"[TRACE] t={t:6.2f} s  blocat {STUCK_TIME:.0f} s în patru labe: reia așezarea")
                            events.append((t, "PATRU_LABE", "blocat: reia așezarea"))
                            t_state, t_stuck = 0.0, 0.0
                            if args_cli.quad == "ciclu":
                                quad_start()
                    elif t_bad > BAD_TIME and clear >= CROUCH_BELOW:
                        switch("RIDICARE", f"răsturnat (piept_jos={chest:.2f}), are loc să se ridice")
                elif state == "RIDICARE":
                    late = gait.t_rise > gait.rise_time + RISE_LATE
                    if rising and (chest < -0.3 or abs(g_b[1]) > 0.7 or h < 0.2 or late):
                        rising = False
                        falls += 1
                        if falls <= GETUP_TRIES and args_cli.quad == "ciclu":
                            print(f"[TRACE] t={t:6.2f} s  ridicarea calculată a eșuat: o ia de la capăt")
                            events.append((t, "RIDICARE", "nu a reușit: reia ridicarea"))
                            getting = "jos"
                            getup.start(target_now())
                        else:
                            print(f"[TRACE] t={t:6.2f} s  ridicarea calculată a eșuat: continuă politica StandUp")
                            events.append((t, "RIDICARE", "traiectoria a eșuat: politica StandUp"))
                    elif getting == "jos" and getup.done:
                        if getup.failed:
                            getting = ""
                            print(f"[TRACE] t={t:6.2f} s  nu s-a putut întoarce pe burtă: continuă politica StandUp")
                            events.append((t, "RIDICARE", "nu s-a putut întoarce: politica StandUp"))
                        elif clear < CROUCH_BELOW:
                            getting = ""
                            switch("PATRU_LABE", "nu are loc să se ridice")
                        else:
                            getting = "asezare"
                            gait.start(getup.q.copy(), already_low=True)
                    elif getting == "asezare" and not gait.settling:
                        getting, rising = "", True
                        gait.start_rise()
                    t_stand = t_stand + dt if (h > STAND_HEIGHT and upright > STAND_UPRIGHT) else 0.0
                    if state != "RIDICARE":
                        pass
                    elif (gait.rise_done and t_stand > RISE_STAND) if rising else t_stand > STAND_TIME and not getting:
                        if clear < CRAWL_BELOW:
                            switch("PATRU_LABE", "în picioare, dar tavanul din față e jos")
                        else:
                            hurt = any(w == "cădere" for _, _, w in events[-4:])
                            switch("MERS", "în picioare")
                            if search and hurt:
                                audio.say("r_ridicat")
                    elif not rising and not getting and clear < CROUCH_BELOW and t_state > RISE_TIMEOUT:
                        switch("PATRU_LABE", "nu are loc să se ridice")

                # --- sunete, pachetul lăsat, salvatorii
                if body is not None:
                    body.pose = here
                    body.settle(t)
                    if drops is not None:
                        drops.update(t)
                    ambient()
                    if windy and px > 8.0:  # sub plăci vântul nu se mai aude
                        windy = False
                        audio.stop("vant")
                if t_report is not None and viewer.rescuers is not None:
                    if not radio and t > t_report + RADIO_WAIT:
                        radio = True
                        body.say("s_receptionat")
                        tell("salvatorii au primit raportul: montează popii și intră")
                        viewer.rescuers.start([{**e, "drum": frames.to_true(e["drum"]) if len(e["drum"]) else e["drum"], "loc": frames.to_true(e["loc"])} for e in exits])
                        men_dose = [Exposure(detector.field) for _ in exits]
                    men = viewer.rescuers.men
                    viewer.rescuers.update(dt)
                    if not rescued:
                        for m, e in zip(men, men_dose):
                            e.add(float(m.xy[0]), float(m.xy[1]), dt)
                    if men and not arrived and men[0].xy[0] > SEARCH_X:
                        arrived = True
                        body.sound("pasi_salvatori", men[0].xy)
                    for what, i in viewer.rescuers.news:
                        e = men[i].exit
                        if what == "ajuns":
                            tell(f"salvatorul {i + 1} e lângă victima {e['victima']}: oxigen și folie termică")
                            if i == 0:
                                body.say("s_ajuns", men[i].xy)
                            audio.play("folie", *place(men[i].xy, body.pose, body.pose[2]))
                            continue
                        tell(f"VICTIMA {e['victima']} PRELUATĂ de salvatori")
                        for tr in brain.tracks:
                            if tr.get("nr") == e["victima"] and tr["state"] == "victima":
                                tr["preluat"] = True
                                if tr.get("raspunde"):
                                    body.say("v_multumesc", tr["pos"])
                    viewer.rescuers.news.clear()
                    if viewer.rescuers.done and not rescued:
                        rescued = True
                        tell("toate victimele sunt preluate; misiune îndeplinită, poți închide fereastra")
                        result = summary(robot_dose, men_dose, sum(bool(k.get("preluat")) for k in brain.tracks), t)
                        for r in result["randuri"]:
                            print(f"[TRACE]   {r['nume']}: {r['fara']} {r['unitate']} fără robot, {r['cu']} {r['unitate']} cu TRACE")
                        try:
                            if web is not None:
                                web.set(rezultat=result)
                            with open(report_path, encoding="utf-8") as f:
                                page = f.read()
                            with open(report_path, "w", encoding="utf-8") as f:
                                f.write(page.replace('<div class="sign">', compare_section(result) + (equipment(onboard.result()) if onboard is not None else "") + '<div class="sign">', 1))
                            pdf.make(report_path)
                            from trace_isaac.tasks.mission.result_panel import ResultPanel  # noqa: PLC0415

                            viewer.result = ResultPanel(result)
                        except Exception as e:  # noqa: BLE001  (misiunea e gata; rezultatul rămâne în consolă)
                            print(f"[TRACE] fereastra cu rezultatul nu s-a putut deschide ({type(e).__name__}: {e})")

                # --- comenzi: țintă la 2 m în față pe axa coridorului, apoi victima
                tx, ty = aim(pose)
                err = wrap(math.atan2(ty - pose[1], tx - pose[0]) - pose[2])
                if state in ("MERS", "GHEMUIT"):
                    vx = (V_WALK if state == "MERS" else V_CROUCH) * max(0.0, math.cos(err))
                    wz = max(-0.8, min(0.8, (1.5 if ground is None else debris.GAIN) * err))
                    halt = (onboard is not None and "senzorii de la bord" not in broken and onboard.warned) or (shaking and not under_weak) or t - t_tilt < TILT_TIME or (paused and not under_weak and (brain is None or brain.phase != "AJUTOR"))
                    if halt:
                        vx, wz = 0.0, 0.0
                        if brain is not None:
                            brain.hold(dt)
                    elif brain is not None and state == "MERS":
                        vx, wz = brain.step(pose, t, hear)
                        # se întoarce pe loc; dacă politica nu îl rotește în 2 s, îi dă și puțină viteză înainte
                        if vx > 0.05 or abs(wz) < 0.2 or abs(wrap(heading - yaw_turn)) > 0.2:
                            t_turn, yaw_turn = t, heading
                        elif t - t_turn > 2.0:
                            vx = 0.15
                    if onboard is not None and "senzorii de la bord" not in broken:  # alunecă, motor cald sau praf: mai încet
                        vx *= onboard.factor
                    if clear < CRAWL_BELOW:  # placă joasă în față: întâi se oprește în picioare
                        vx, wz = 0.0, 0.0
                elif state == "PATRU_LABE" and args_cli.quad == "ciclu" and quad_mode == "ciclu":
                    # încetinește când e strâmb, dar nu se oprește: rotirea cere și ea pași
                    vx = 0.0 if gait.settling else QUAD_VX * max(0.3, math.cos(err))
                    wz = 0.0 if gait.settling else max(-QUAD_WZ, min(QUAD_WZ, 1.5 * err))
                    if (paused or shaking) and not under_weak:
                        vx, wz = 0.0, 0.0
                elif state == "PATRU_LABE":
                    if quad_mode == "intoarcere":
                        vx, wz = 0.0, 0.0
                    elif t_state < CRAWL_SETTLE:  # întâi coboară în patru labe, aproape pe loc
                        vx, wz = 0.1, 0.0
                    else:
                        vx, wz = max(CRAWL_MIN_VX, 0.3 * math.cos(err)), max(-0.5, min(0.5, 1.5 * err))
                else:
                    vx, wz = 0.0, 0.0
                if state == "GASIT" and brain is not None and viewer.rescuers is not None and t_state > 1.0:
                    # se întoarce pe loc spre cea mai apropiată victimă, ca salvatorii să se vadă și pe camera lui
                    near = min((k["pos"] for k in brain.tracks if k["state"] == "victima"), default=None,
                               key=lambda q: math.hypot(q[0] - pose[0], q[1] - pose[1]))
                    if near is not None:
                        turn = wrap(math.atan2(near[1] - pose[1], near[0] - pose[0]) - pose[2])
                        wz = 0.0 if abs(turn) < 0.2 else max(-0.6, min(0.6, 1.5 * turn))
                vel_cmd.set(vx, 0.0, wz)
                crouch = body is not None and body.height is not None and state == "MERS"
                brace = state == "MERS" and not under_weak and (shaking or (onboard is not None and "senzorii de la bord" not in broken and onboard.warned))
                height_cmd.h_sampled[:] = body.height if crouch else min(h_nominal, BRACE) if brace else h_nominal

                policy = {"MERS": "multimode", "GHEMUIT": "multimode", "GASIT": "multimode",
                          "PATRU_LABE": "crawl", "RIDICARE": "standup"}[state]
                if state == "GASIT" and events[-2][1] == "PATRU_LABE":
                    policy = "crawl"
                if policy == "crawl" and args_cli.quad == "ciclu":
                    # răsturnat în timpul ciclului -> politica Crawl; înapoi în patru labe -> reia ciclul
                    if quad_mode == "ciclu":
                        t_tip = t_tip + dt if chest < TIP_CHEST and not gait.settling else 0.0
                        if t_tip > TIP_TIME or (
                            gait.settling and ((gait.t > gait.ends[-1] and chest < TIP_CHEST) or (h < 0.28 and chest < 0.2))
                        ):
                            print(f"[TRACE] t={t:6.2f} s  răsturnat în patru labe: se întoarce la loc")
                            events.append((t, state, "răsturnat: se întoarce la loc"))
                            quad_right()
                    elif quad_mode == "intoarcere":
                        if getup.done and not getup.failed:
                            quad_start()
                        elif getup.failed:
                            print(f"[TRACE] t={t:6.2f} s  nu s-a putut întoarce: redresare cu politica Crawl")
                            events.append((t, state, "redresare cu politica Crawl"))
                            quad_mode, t_tip = "politica", 0.0
                    else:
                        t_tip = t_tip + dt if chest > UP_CHEST and speed < 0.3 else 0.0
                        if t_tip > UP_TIME:
                            print(f"[TRACE] t={t:6.2f} s  redresat: reia ciclul de patru labe")
                            events.append((t, state, "redresat: reia ciclul"))
                            quad_start()
                    if quad_mode == "ciclu":
                        still = state == "GASIT"
                        q_ref = gait.step(dt, 0.0 if still else vx, 0.0 if still else wz)
                        policy = "ciclu"
                if rising:
                    q_ref = gait.rise_step(
                        dt, g_b, ang_b,
                    )
                    policy = "ciclu"
                if (state == "RIDICARE" and getting == "jos") or (policy == "crawl" and quad_mode == "intoarcere"):
                    q_ref = getup.step(dt, g_b, ang_b)
                    policy = "ciclu"
                elif state == "RIDICARE" and getting == "asezare":
                    q_ref = gait.step(dt, 0.0, 0.0)
                    policy = "ciclu"
                if policy == "ciclu":
                    action = ((torch.as_tensor(q_ref, dtype=q_def.dtype, device=dev) - q_def) / act_scale).unsqueeze(0)
                else:
                    action = policies[policy](observe(policy))
                # tranziție lină: la schimbarea politicii, pornește de la ultima acțiune a celei vechi și trece
                # liniar spre cea nouă în BLEND_TIME (altfel articulațiile sar dintr-o postură în alta)
                if policy != cur_policy:
                    # spre patru labe nu se amestecă: o postură la jumătate între mers și târâre dezechilibrează
                    cur_policy, a_hold, t_blend = policy, (None if policy in ("crawl", "ciclu") else a_last), 0.0
                if a_hold is not None and t_blend < BLEND_TIME:
                    w = t_blend / BLEND_TIME
                    action = (1.0 - w) * a_hold + w * action
                    t_blend += dt
                a_last = action.clone()
                if state == "PATRU_LABE" or rising or getting:
                    d = robot.data
                    quad_log.append(np.r_[t, 2.0 if rising else float(quad_mode == "ciclu"), gait.t_rise if rising else gait.t, vx, wz, torch.cat([
                        d.root_pos_w.torch[0], d.root_quat_w.torch[0], d.root_lin_vel_w.torch[0], d.root_ang_vel_w.torch[0],
                        d.joint_pos.torch[0], d.joint_vel.torch[0], q_def + act_scale * action[0]]).cpu().numpy()])
                    if len(quad_log) == 1:
                        print(f"[TRACE] jurnal patru labe: {quad_out}")
                    if len(quad_log) % 250 == 0:  # la 5 s, ca să rămână și dacă fereastra e închisă brusc
                        save_quad()
                if shaker is not None:
                    guard("podeaua care se mișcă", shaker.step, viewer.shock.t if shaking else None, dt)
                c1 = time.perf_counter()
                env.step(action)
                c2 = time.perf_counter()
                spent += (c1 - c0, c2 - c1)
                slowest = max(slowest, c1 - c0)

                rows.append(
                    (round(t, 3), state, round(px, 3), round(py, 3), round(h, 3),
                     round(min(clear, 9.99), 3), round(vx, 3), round(wz, 3), round(upright, 3), round(chest, 3),
                     round(speed, 3))
                )
                t += dt
                t_state += dt
                if t - t_pace >= 5.0:  # ține PC-ul pasul cu ceasul simulării?
                    now = time.time()
                    paces.append((now - wall1) / (t - t_pace))
                    wall1, t_pace = now, t
                    calm += 1
                    if args_cli.calitate == "auto" and calm > PAUSE and min(paces[-2:]) > LAG:
                        calm = 0
                        guard("ajustarea imaginii", adjust)
                if not args_cli.no_real_time:
                    lag = wall0 + t - time.time()
                    if lag > 0:
                        time.sleep(lag)
                    elif lag < -0.5:  # după un cadru lent nu recuperează derulând misiunea pe repede înainte
                        wall0 -= lag

        # --- jurnal
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "mod", "x", "y", "h_bazin", "spatiu_liber", "vx_cmd", "wz_cmd", "vertical", "piept_jos", "viteza"])
            w.writerows(rows)
        if quad_log:
            save_quad()
        print("\n[TRACE] rezumat misiune:")
        for te, st, why in events:
            print(f"   t={te:6.2f} s  {st:9s} {why}")
        if bricks is not None and bricks.first is not None:
            print(f"[TRACE] obstacole pe jos: {len(ground.found)} recunoscute; cărămizi mutate de robot: {bricks.moved()} din "
                  f"{len(bricks.assets)}; cea mai mică distanță talpă–cărămidă: {bricks.near * 100:.0f} cm")
        if paces:
            print(f"[TRACE] 1 s de misiune a durat în medie {sum(paces) / len(paces):.2f} s reale")
        if rows:
            a, b = spent / len(rows) * 1000
            print(f"[TRACE] un pas de {dt * 1000:.0f} ms a durat în medie {a + b:.1f} ms: {b:.1f} ms Isaac (fizică și imagine), {a:.1f} ms calculele "
                  f"misiunii (cel mai lung {slowest * 1000:.0f} ms)" + (f"; ajustări: {', '.join(eased)}" if eased else ""))
        if matcher is not None:
            print(f"[TRACE] localizare proprie: {matcher.fixes} corecții după pereți, abaterea cea mai mare {onboard.worst_error * 100:.0f} cm")
        print(f"[TRACE] traseu salvat în {out}")
        print(f"[TRACE] zonele scenei (x față de start): {env_cfg.zones}")
        pdf.close()
        audio.close()
        if web is not None:
            web.close()
        viewer.close()
        env.close()


if __name__ == "__main__":
    main()
