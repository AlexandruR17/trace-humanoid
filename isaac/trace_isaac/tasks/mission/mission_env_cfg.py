"""TRACE-G1-Mission: misiunea completă, cu un singur robot condus de automatul de misiune.

Nu se antrenează nimic aici. Mediul calculează, la fiecare pas, observațiile pentru TOATE cele trei politici
(câte un grup de observații, identic cu cel din antrenament), iar scriptul `scripts/trace_mission.py`
alege politica activă după starea misiunii:
  - `multimode`: mers / ghemuit (politica A1);
  - `standup`:   ridicare după cădere sau după târâre (politica A3);
  - `crawl`:     târâre sub plăci foarte joase (politica A5).

Două scene:
  - `TRACE-G1-Mission`:          cartier în stil bucureștean cu un bloc P+4 prăbușit (`site.py` + `city.py`);
  - `TRACE-G1-Mission-Corridor`: coridorul simplu de test (`building.py`).
"""
import copy

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.core.velocity import mdp

from ...robots import G1_REALISTIC_CFG
from ..crawl.crawl_env_cfg import TraceG1CrawlEnvCfg
from ..multimode.multimode_env_cfg import TraceG1MultiModeEnvCfg, TraceSceneCfg
from ..standup.standup_env_cfg import TraceG1StandUpEnvCfg
from . import mdp as ms_mdp
from .debris import LAYOUT, brick_cfg
from .building import CollapsedBuildingTerrainCfg
from .city import BucharestDistrictCfg
from .site import CollapsedBlockSiteCfg
from .uniform import KIT_MASS, KIT_SIZE, LIGHT_H, LIGHT_MASS, LIGHT_R, spawn_dressed_g1


def _generator(sub_terrain) -> TerrainGeneratorCfg:
    return TerrainGeneratorCfg(
        size=sub_terrain.size,
        border_width=1.0,
        num_rows=1,
        num_cols=1,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=False,
        sub_terrains={"scene": sub_terrain},
    )


SITE = CollapsedBlockSiteCfg(proportion=1.0)
CORRIDOR = CollapsedBuildingTerrainCfg(proportion=1.0)


def _victim(name: str) -> RigidObjectCfg:
    """O victimă, pentru fizică: o capsulă de mărimea unui om, întinsă pe jos."""
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CapsuleCfg(
            radius=0.18,
            height=1.35,
            axis="X",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.45, 0.25)),
        ),
    )


def _load(name: str, shape, mass: float) -> RigidObjectCfg:
    """O piesă din pachetul de ajutor: așteaptă în curte până când robotul o lasă lângă victimă (`uniform.Drops`)."""
    shape.rigid_props = sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0)
    shape.mass_props = sim_utils.MassPropertiesCfg(mass=mass)
    shape.collision_props = sim_utils.CollisionPropertiesCfg()
    shape.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.26, 0.02))
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=shape)


@configclass
class MissionSceneCfg(TraceSceneCfg):
    victim = _victim("Victim")


@configclass
class DistrictSceneCfg(MissionSceneCfg):
    victim2 = _victim("Victim2")
    kit = _load("Kit", sim_utils.CuboidCfg(size=KIT_SIZE), KIT_MASS)
    beacon = _load("Beacon", sim_utils.CylinderCfg(radius=LIGHT_R, height=LIGHT_H), LIGHT_MASS)
    city = AssetBaseCfg(prim_path="/World/City", spawn=BucharestDistrictCfg())


@configclass
class MissionObservationsCfg:
    multimode: ObsGroup = None
    standup: ObsGroup = None
    crawl: ObsGroup = None


def _policy_obs(env_cfg) -> ObsGroup:
    group = copy.deepcopy(env_cfg.observations.policy)
    group.enable_corruption = False  # fără zgomot la rulare
    return group


@configclass
class TraceG1MissionEnvCfg(TraceG1MultiModeEnvCfg):
    """Cartierul cu blocul prăbușit."""

    scene: DistrictSceneCfg = DistrictSceneCfg(num_envs=1, env_spacing=2.5)
    observations: MissionObservationsCfg = MissionObservationsCfg()

    # informații folosite de scriptul de misiune
    victim_offset: tuple = (
        SITE.victim_pos[0] - SITE.start_x,
        SITE.victim_pos[1],
        SITE.victim_pos[2],
    )
    zones: str = (
        f"ghemuit {SITE.crouch_x[0] - SITE.start_x:.1f}–{SITE.crouch_x[1] - SITE.start_x:.1f} m, "
        f"târâre {SITE.crawl_x[0] - SITE.start_x:.1f}–{SITE.crawl_x[1] - SITE.start_x:.1f} m, "
        f"cameră {SITE.room_x[0] - SITE.start_x:.1f}–{SITE.room_x[1] - SITE.start_x:.1f} m, "
        f"camera a doua {SITE.room2_x[0] - SITE.start_x:.1f}–{SITE.room2_x[1] - SITE.start_x:.1f} m"
    )
    free_camera: tuple = ((-48.0, -38.0, 26.0), (-4.0, 0.0, 2.0))

    def _scene_terrain(self):
        self.scene.terrain.terrain_generator = _generator(SITE)
        # beton în loc de gresia din mediile de antrenament
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.56, 0.53))

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 600.0
        self.scene.num_envs = 1

        # scena; robotul complet cu cuplurile reale (același robot pentru toate politicile)
        self._scene_terrain()
        self.scene.terrain.max_init_terrain_level = None
        self.scene.robot = replace(G1_REALISTIC_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.curriculum.terrain_levels = None

        # comenzi: viteza o setează scriptul; înălțimea = nominală, limitată automat după tavan
        self.commands.base_velocity = ms_mdp.ManualVelocityCommandCfg()
        self.commands.base_height.rel_nominal_envs = 1.0
        self.commands.base_height.resampling_time_range = (1.0e6, 1.0e6)

        # observații: câte un grup pentru fiecare politică, exact ca la antrenament
        self.observations.multimode = _policy_obs(TraceG1MultiModeEnvCfg())
        self.observations.standup = _policy_obs(TraceG1StandUpEnvCfg())
        self.observations.crawl = _policy_obs(TraceG1CrawlEnvCfg())

        # terminări: doar timpul (căderile le tratează automatul de misiune)
        self.terminations.base_contact = None

        # evenimente: start în picioare, cu fața spre +x; fără perturbații
        self.events.add_base_mass = None
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_uniform, mode="reset", params={"pose_range": {}, "velocity_range": {}}
        )
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.place_victim = EventTerm(
            func=ms_mdp.place_relative_to_origin,
            mode="reset",
            params={"offset": self.victim_offset, "asset_cfg": SceneEntityCfg("victim")},
        )

        if hasattr(self.scene, "victim2"):  # doar în cartier
            self.events.place_victim2 = EventTerm(
                func=ms_mdp.place_relative_to_origin,
                mode="reset",
                params={
                    "offset": (SITE.victim2_pos[0] - SITE.start_x, SITE.victim2_pos[1], SITE.victim2_pos[2]),
                    "asset_cfg": SceneEntityCfg("victim2"),
                },
            )

            # pachetul: în curte, departe de drum; robotul îl duce ca masă în plus pe trunchi, până când îl lasă
            for i, name in enumerate(("kit", "beacon")):
                setattr(self.events, f"place_{name}", EventTerm(
                    func=ms_mdp.place_relative_to_origin, mode="reset",
                    params={"offset": (-3.0, 9.0 + i, 0.08), "asset_cfg": SceneEntityCfg(name)}))
            # cărămizi și bucăți de beton libere pe traseu (`debris.py`): robotul trebuie să le vadă și să le ocolească
            for i, (size, x, y, yaw) in enumerate(LAYOUT):
                setattr(self.scene, f"brick_{i}", brick_cfg(f"Brick_{i}", size))
                setattr(self.events, f"place_brick_{i}", EventTerm(
                    func=ms_mdp.place_relative_to_origin, mode="reset",
                    params={"offset": (x - SITE.start_x, y, size[2] / 2 + 0.005), "asset_cfg": SceneEntityCfg(f"brick_{i}"), "yaw": yaw}))
            self.events.kit_mass = EventTerm(
                func=mdp.randomize_rigid_body_mass, mode="startup",
                params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link"), "operation": "add",
                        "mass_distribution_params": (KIT_MASS + LIGHT_MASS, KIT_MASS + LIGHT_MASS)})
            self.scene.robot.spawn = copy.deepcopy(self.scene.robot.spawn)  # nu și pentru celelalte medii
            self.scene.robot.spawn.func = spawn_dressed_g1

        # camera urmărește robotul (din spate-stânga, ușor de sus)
        self.viewer = ViewerCfg(eye=(-3.0, 2.5, 2.0), lookat=(1.0, 0.0, 0.3), origin_type="asset_root", asset_name="robot")


@configclass
class TraceG1MissionCorridorEnvCfg(TraceG1MissionEnvCfg):
    """Coridorul simplu de test (fără cartier)."""

    scene: MissionSceneCfg = MissionSceneCfg(num_envs=1, env_spacing=2.5)
    victim_offset: tuple = (
        CORRIDOR.victim_pos[0] - CORRIDOR.start_x,
        CORRIDOR.victim_pos[1] - CORRIDOR.size[1] / 2.0,
        CORRIDOR.victim_pos[2],
    )
    zones: str = (
        f"ghemuit {CORRIDOR.crouch_zone[0] - CORRIDOR.start_x:.1f}–{CORRIDOR.crouch_zone[1] - CORRIDOR.start_x:.1f} m, "
        f"târâre {CORRIDOR.crawl_zone[0] - CORRIDOR.start_x:.1f}–{CORRIDOR.crawl_zone[1] - CORRIDOR.start_x:.1f} m"
    )
    free_camera: tuple = ((-15.0, -7.0, 7.0), (-6.0, 0.0, 0.0))

    def _scene_terrain(self):
        self.scene.terrain.terrain_generator = _generator(CORRIDOR)
