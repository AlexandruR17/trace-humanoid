"""TRACE-G1-Crawl (v1–v6): G1 care se târăște sub un plafon jos, după comanda de viteză.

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

v4 (după testul de misiune M5: robotul se împiedica de molozul de la intrarea în bloc și cădea pe spate
la trecerea din mers în târâre):
  - teren cu moloz mărunt ca în misiune (8–35 cm, 3–10 cm înălțime) pe 75% din dale;
  - roboții porniți în picioare au deja viteză înainte de 0–0.6 m/s (vin din mers);
  - fine-tune din v3.

v5 (după misiunea cu MultiMode v3: în patru labe robotul ținea fundul sus și capul aproape de sol, „mergea cu
capul”, pentru că `torso_lift` răsplătea doar talia; vrem patru labe adevărate, pe mâini și pe genunchi):
  - recompensă pentru umerii ridicați pe brațe (0.15 m pe sol -> 0.35 m sprijinit);
  - penalizare când umerii coboară sub talie (postura „fundul sus, capul jos”);
  - penalizare când creștetul capului coboară sub 0.20 m;
  - recompensă mică pentru genunchi pe sol (sprijin pe mâini și genunchi, picioarele flexate);
  - fine-tune din v4.

v6 (după testul M7: la trecerea din ghemuit în patru labe robotul a căzut pe spate, apoi a rămas șezând,
pentru că v5 coboară mai greu din picioare și genunchii nu atingeau solul):
  - 50% din episoade pornesc în picioare (v5: 30%), cu viteză 0–0.6 m/s;
  - penalizare când pieptul e orientat în sus (căzut pe spate);
  - recompensa pentru genunchi pe sol crește de la 0.25 la 1.0 (coborâre prin îngenunchere, sprijin pe mâini și genunchi);
  - fine-tune din v5.

v7 (după A12: genunchii tot nu atingeau solul, `knee_support` 0.001; contactul e un semnal 0/1 rar,
pe care politica nu-l găsește dacă nu pune deja genunchii jos):
  - recompensă continuă pentru genunchii coborâți (`knees_low`: 0 la 0.35 m, 1 la 0.08 m), pondere 2.0;
  - fine-tune din v6.

v8 (după testul M8: robotul coboară în patru labe, apoi stă nemișcat la comanda de 0.26 m/s; `crawl_lin_vel`
dădea 0.88 din 1.5 și pentru stat pe loc, iar v5–v7 au 0.83–1.01, deci au învățat mai ales să stea):
  - `crawl_progress` și `turn_progress`: 0 puncte pe loc, maxim la viteza comandată;
  - comanda înainte pornește de la 0.1 m/s (v7: 0), pe lângă 10% episoade cu comanda 0;
  - penalizare când bazinul trece de 0.8 m/s (coborâre bruscă);
  - `knees_low` scade de la 2.0 la 1.0: picioarele flexate ajung, genunchii nu trebuie puși pe sol;
  - `entropy_coef` 0.004 (v7: 0.008), ca mersul să nu depindă de zgomotul din antrenament;
  - fine-tune din v7.
"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import G1Rewards, G1RoughEnvCfg

from ...robots import G1_REALISTIC_CFG
from ..standup import mdp as su_mdp
from . import mdp as cr_mdp
from .terrain import DebrisFieldCfg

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
    # v5
    shoulders_lift = RewTerm(
        func=cr_mdp.shoulders_lift, weight=1.5, params={"low": 0.15, "high": 0.35, "asset_cfg": TORSO}
    )
    head_below_waist = RewTerm(
        func=cr_mdp.head_below_waist, weight=-8.0, params={"tolerance": 0.05, "asset_cfg": TORSO}
    )
    head_clearance = RewTerm(func=cr_mdp.head_clearance, weight=-15.0, params={"min_height": 0.20, "asset_cfg": TORSO})
    # v6
    chest_up = RewTerm(func=cr_mdp.chest_up, weight=-2.0, params={"asset_cfg": TORSO})
    knee_support = RewTerm(
        func=mdp.undesired_contacts,  # numără genunchii pe sol; cu pondere pozitivă devine recompensă
        weight=1.0,  # v6 (v5: 0.25)
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_knee_link"), "threshold": 1.0},
    )
    # v7: semnal continuu pentru genunchi jos (0.35 m -> 0, 0.08 m -> 1; genunchiul în picioare e la ~0.3 m)
    knees_low = RewTerm(
        func=cr_mdp.knees_low,
        weight=1.0,  # v8 (v7: 2.0)
        params={"low": 0.08, "high": 0.35, "asset_cfg": SceneEntityCfg("robot", body_names=".*_knee_link")},
    )
    # v8: pe loc = 0 puncte, la viteza comandată = maxim
    crawl_progress = RewTerm(
        func=cr_mdp.crawl_progress, weight=3.0, params={"command_name": "base_velocity", "asset_cfg": TORSO}
    )
    turn_progress = RewTerm(
        func=cr_mdp.turn_progress, weight=1.0, params={"command_name": "base_velocity", "asset_cfg": TORSO}
    )
    pelvis_overspeed = RewTerm(func=cr_mdp.pelvis_overspeed, weight=-2.0, params={"max_speed": 0.8, "asset_cfg": TORSO})


@configclass
class TraceG1CrawlEnvCfg(G1RoughEnvCfg):
    rewards: CrawlRewards = CrawlRewards()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 15.0

        # scenă (v4): podea cu moloz mărunt ca în misiune (75% din dale) și podea curată (25%),
        # robot complet (mâini și genunchi cu coliziuni), fără scaner
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=2.0,
            num_rows=6,
            num_cols=10,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            curriculum=False,
            sub_terrains={
                "moloz": DebrisFieldCfg(proportion=0.75),
                "plat": MeshPlaneTerrainCfg(proportion=0.25),
            },
        )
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
        cmd.ranges.lin_vel_x = (0.1, 0.4)  # v8 (v7: de la 0.0); misiunea comandă 0.1–0.3 m/s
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
            params={
                "stand_prob": 0.5,  # v6 (v5: 0.3)
                "prone_prob": 0.85,
                "tilt_noise": 0.3,
                "side_noise": 0.3,
                "stand_speed_range": (0.0, 0.6),  # v4: pornește din mers, ca în misiune
            },
        )
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (-0.3, 0.3), "velocity_range": (0.0, 0.0)},
        )
        self.events.push_robot = None
        self.events.base_external_force_torque = None
