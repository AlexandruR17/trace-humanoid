"""TRACE-G1-Mission: scena clădirii prăbușite, cu un singur robot condus de automatul de misiune.

Nu se antrenează nimic aici. Mediul calculează, la fiecare pas, observațiile pentru TOATE cele trei politici
(câte un grup de observații, identic cu cel din antrenament), iar scriptul `scripts/trace_mission.py`
alege politica activă după starea misiunii:
  - `multimode`: mers / ghemuit (politica A1);
  - `standup`:   ridicare după cădere sau după târâre (politica A3);
  - `crawl`:     târâre sub plăci foarte joase (politica A5).
Toate folosesc același spațiu de acțiuni (poziții țintă pentru cele 37 de articulații).
"""
import copy

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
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
from .building import CollapsedBuildingTerrainCfg

BUILDING = CollapsedBuildingTerrainCfg(proportion=1.0)
# poziția victimei față de punctul de start (originea mediului)
VICTIM_OFFSET = (
    BUILDING.victim_pos[0] - BUILDING.start_x,
    BUILDING.victim_pos[1] - BUILDING.size[1] / 2.0,
    BUILDING.victim_pos[2],
)

BUILDING_TERRAIN = TerrainGeneratorCfg(
    size=BUILDING.size,
    border_width=1.0,
    num_rows=1,
    num_cols=1,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={"building": BUILDING},
)


@configclass
class MissionSceneCfg(TraceSceneCfg):
    # victima: o capsulă de mărimea unui om, întinsă pe jos (va primi temperatura ~36 °C la camera termică)
    victim = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Victim",
        spawn=sim_utils.CapsuleCfg(
            radius=0.18,
            height=1.35,
            axis="X",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.45, 0.25)),
        ),
    )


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
    scene: MissionSceneCfg = MissionSceneCfg(num_envs=1, env_spacing=2.5)
    observations: MissionObservationsCfg = MissionObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 600.0
        self.scene.num_envs = 1

        # scena: clădirea prăbușită, robotul complet cu cuplurile reale (același robot pentru toate politicile)
        self.scene.terrain.terrain_generator = BUILDING_TERRAIN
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

        # evenimente: start în picioare, cu fața spre capătul coridorului; fără perturbații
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
            params={"offset": VICTIM_OFFSET, "asset_cfg": SceneEntityCfg("victim")},
        )

        # camera urmărește robotul (din spate-stânga, ușor de sus)
        self.viewer = ViewerCfg(eye=(-3.0, 2.5, 2.0), lookat=(1.0, 0.0, 0.3), origin_type="asset_root", asset_name="robot")
