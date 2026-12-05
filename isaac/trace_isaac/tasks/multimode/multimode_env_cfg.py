"""TRACE-G1-MultiMode: G1 care merge în picioare sau ghemuit, după comanda de înălțime și tavanul din față.

Pornește de la mediul oficial Isaac-Velocity-Rough-G1 și adaugă:
  - teren cu tavane joase (placă prăbușită) amestecat cu terenul accidentat standard;
  - un al doilea scaner (raze în sus) care măsoară tavanul din fața robotului;
  - comanda `base_height` (înălțimea bazinului), observată de politică;
  - recompensă pentru urmărirea înălțimii.
Contactul trunchiului/capului cu tavanul încheie episodul (terminarea `base_contact` pe torso_link).

v2 (după primul test de misiune, unde robotul abia înainta ghemuit sub placa de 1.15 m): robotul complet
cu limitele reale de cuplu (`G1_REALISTIC_CFG`), același ca la StandUp, Crawl și în misiune.
v1 fusese antrenat pe `G1_MINIMAL_CFG` (coliziuni reduse, 300 N·m). Fine-tune din v1.

v3 (după testul de misiune M2, unde sub placa de 1.15 m robotul înainta în genunchi, cu brațele ridicate):
  - penalizare pentru contactul genunchilor cu solul (-1.0);
  - penalizarea brațelor depărtate de poziția normală dublată (-0.1 -> -0.2);
  - fine-tune din v2.
"""
import copy

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import G1Rewards, G1RoughEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import CommandsCfg, MySceneCfg, ObservationsCfg

from ...robots import G1_REALISTIC_CFG
from . import mdp as trace_mdp
from .terrains import LowCeilingTerrainCfg


def _trace_terrains():
    gen = copy.deepcopy(ROUGH_TERRAINS_CFG)
    # 40% tavane joase, restul terenul accidentat standard (proporții scalate)
    for sub in gen.sub_terrains.values():
        sub.proportion *= 0.6
    gen.sub_terrains["low_ceiling"] = LowCeilingTerrainCfg(proportion=0.4)
    return gen


@configclass
class TraceSceneCfg(MySceneCfg):
    ceiling_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.4, 0.0, 0.0)),  # grila e centrată la 0.4 m în față
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.25, size=[1.5, 1.0], direction=(0.0, 0.0, 1.0)),
        max_distance=3.0,
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class TraceCommandsCfg(CommandsCfg):
    base_height = trace_mdp.BaseHeightCommandCfg(asset_name="robot")


@configclass
class TraceObservationsCfg:
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        height_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_height"})
        ceiling_scan = ObsTerm(
            func=trace_mdp.ceiling_scan,
            params={"sensor_cfg": SceneEntityCfg("ceiling_scanner")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class TraceRewards(G1Rewards):
    track_base_height_exp = RewTerm(
        func=trace_mdp.track_base_height_exp, weight=1.0, params={"command_name": "base_height", "std": 0.05}
    )
    # v3: mersul ghemuit se face pe tălpi, nu în genunchi
    knee_contact = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_knee_link"), "threshold": 1.0},
    )


@configclass
class TraceG1MultiModeEnvCfg(G1RoughEnvCfg):
    scene: TraceSceneCfg = TraceSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: TraceCommandsCfg = TraceCommandsCfg()
    observations: TraceObservationsCfg = TraceObservationsCfg()
    rewards: TraceRewards = TraceRewards()

    def __post_init__(self):
        super().__post_init__()
        # v2: robotul complet, cu cuplurile reale
        self.scene.robot = replace(G1_REALISTIC_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        # teren: accidentat + tavane joase (curriculum activat de clasa de bază)
        self.scene.terrain.terrain_generator = _trace_terrains()
        self.scene.terrain.terrain_generator.curriculum = True
        # scanerul de sol pornește din trunchi (nu de la 20 m), altfel razele lovesc tavanul
        self.scene.height_scanner.offset = RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0))
        self.scene.ceiling_scanner.update_period = self.decimation * self.sim.dt
        # sub tavan robotul merge mai încet (ca în planificator: 0.35 m/s ghemuit)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.8)
        # v3: brațele pe lângă corp (nu ridicate spre tavan)
        self.rewards.joint_deviation_arms.weight = -0.2
