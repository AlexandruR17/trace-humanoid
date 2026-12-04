"""TRACE-G1-Crawl (v1): G1 care se târăște sub un plafon jos, după comanda de viteză.

Pornește de la mediul G1 rough și schimbă:
  - teren plat, robotul complet cu limitele reale de cuplu (`G1_REALISTIC_CFG`, ca la StandUp v2);
  - resetare pe burtă (căzut de la 0.35–0.50 m), cu articulațiile perturbate;
  - plafon virtual la 0.65 m: bazinul, trunchiul și capul (estimat) sunt penalizate dacă trec peste;
  - comenzi de viteză în „cadrul de târâre” (înainte = direcția capului), 0–0.4 m/s și rotire ±0.5 rad/s;
  - contactul trunchiului cu solul NU încheie episodul.
Politica e liberă să aleagă stilul (pe coate sau în patru labe); recompensa `chest_down` o ține cu fața în jos.

v2 (după v1, care aluneca pe burtă împingându-se cu brațele, cu un picior ridicat în aer):
  - penalizare pentru contactul bazinului / trunchiului cu solul -> corpul trebuie ridicat (în patru labe);
  - recompensă densă pentru înălțimea trunchiului (0.15 m pe sol -> 0.35 m în patru labe);
  - penalizare pentru gleznele ridicate peste 0.30 m.

v3 (după primul test de misiune: robotul trecea pe târâre din mers ghemuit și cădea pe spate, iar politica
nu văzuse niciodată nici poziția în picioare, nici pe cea pe spate):
  - 30% din episoade pornesc în picioare (trebuie să coboare singur sub plafonul de 0.65 m);
  - din cele care pornesc căzute, 15% sunt pe spate (trebuie să se întoarcă pe burtă).
  - fine-tune din v2.
"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import G1Rewards, G1RoughEnvCfg

from ...robots import G1_REALISTIC_CFG
from ..standup import mdp as su_mdp
from . import mdp as cr_mdp

CEILING_HEIGHT = 0.65  # [m]
TORSO = SceneEntityCfg("robot", body_names="torso_link")


@configclass
class CrawlRewards(G1Rewards):
    crawl_lin_vel = RewTerm(
        func=cr_mdp.track_crawl_lin_vel_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": 0.25, "asset_cfg": TORSO},
    )
    ceiling = RewTerm(
        func=cr_mdp.ceiling_violation, weight=-4.0, params={"ceiling": CEILING_HEIGHT, "asset_cfg": TORSO}
    )
    chest_down = RewTerm(func=cr_mdp.chest_down, weight=0.5, params={"asset_cfg": TORSO})
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-4)
    # v2
    belly_contact = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["pelvis", "torso_link"]), "threshold": 1.0},
    )
    torso_lift = RewTerm(func=cr_mdp.torso_lift, weight=1.0, params={"low": 0.15, "high": 0.35, "asset_cfg": TORSO})
    feet_high = RewTerm(
        func=cr_mdp.body_height_excess,
        weight=-2.0,
        params={"max_height": 0.30, "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link")},
    )


@configclass
class TraceG1CrawlEnvCfg(G1RoughEnvCfg):
    rewards: CrawlRewards = CrawlRewards()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 15.0

        # scenă: teren plat, robot complet (mâini și genunchi cu coliziuni), fără scaner
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.scene.robot = replace(G1_REALISTIC_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.observations.policy.height_scan = None
        self.curriculum.terrain_levels = None

        # comenzi: fără „heading” (direcția bazinului nu are sens pe burtă), viteze mici
        cmd = self.commands.base_velocity
        cmd.heading_command = False
        cmd.rel_heading_envs = 0.0
        cmd.rel_standing_envs = 0.1
        cmd.debug_vis = False  # săgețile se desenează în cadrul bazinului, care aici arată în jos
        cmd.ranges.lin_vel_x = (0.0, 0.4)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (-0.5, 0.5)

        # recompense: urmărirea vitezei în cadrul de târâre înlocuiește varianta din cadrul bazinului
        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp.weight = 1.0  # viteza de rotire în cadrul lumii, rămâne valabilă
        self.rewards.feet_air_time = None
        self.rewards.feet_slide = None
        self.rewards.termination_penalty = None
        self.rewards.flat_orientation_l2 = None
        self.rewards.ang_vel_xy_l2 = None  # pe burtă, axa x a bazinului e verticala: ar pedepsi rotirea
        self.rewards.lin_vel_z_l2 = None
        self.rewards.joint_deviation_arms = None  # brațele sunt picioare din față
        self.rewards.joint_deviation_hip.weight = -0.05
        self.rewards.joint_deviation_torso.weight = -0.05
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[".*"])
        self.rewards.dof_acc_l2.weight = -1.0e-7

        # terminări: doar expirarea timpului
        self.terminations.base_contact = None

        # evenimente: pornește căzut pe burtă
        self.events.reset_base = EventTerm(
            func=su_mdp.reset_fallen,
            mode="reset",
            params={"stand_prob": 0.3, "prone_prob": 0.85, "tilt_noise": 0.3, "side_noise": 0.3},
        )
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (-0.3, 0.3), "velocity_range": (0.0, 0.0)},
        )
        self.events.push_robot = None
        self.events.base_external_force_torque = None
