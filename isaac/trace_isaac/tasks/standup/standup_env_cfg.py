"""TRACE-G1-StandUp (v2): G1 care se ridică de jos după o cădere.

Pornește de la mediul G1 rough (aceleași acțiuni, actuatori și penalizări de netezime) și schimbă:
  - teren plat, fără comenzi de viteză și fără scaner de înălțime;
  - robotul complet (g1.usd, cu coliziuni pe brațe și genunchi; varianta „minimal” nu are mâini de sprijin);
  - resetare în poziție căzută (pe burtă, pe spate sau pe o parte), cu 10% din medii pornind în picioare;
  - contactul trunchiului cu solul NU mai încheie episodul (e chiar necesar pentru ridicare);
  - recompense: înălțimea bazinului, bazin și trunchi verticale, bonus când stă în picioare și nemișcare după ridicare.

v2 (după v1, care „sărea” în picioare în ~1.5 s, cu brațele în poziții ciudate):
  - limite de cuplu/viteză ca la G1 real (`trace_isaac.robots.G1_REALISTIC_CFG`);
  - penalizare pe viteza verticală a bazinului peste 0.8 m/s (fără sărituri);
  - penalizare pe viteza articulațiilor;
  - după ridicare: brațele și șoldurile trebuie să revină la postura implicită.

v3 (după misiunea cu MultiMode v3: la ieșirea de sub placă, robotul se ridica brusc din patru labe):
  - viteza verticală maximă a bazinului scade de la 0.8 la 0.4 m/s, cu penalizare dublă;
  - penalizarea pe schimbarea bruscă a acțiunilor crește de la −0.01 la −0.03;
  - 70% din căderi sunt pe burtă (v2: 50%), poziția din care iese din târâre;
  - fine-tune din v2.
"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace


from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import G1Rewards, G1RoughEnvCfg

from ...robots import G1_REALISTIC_CFG
from . import mdp as su_mdp


@configclass
class StandUpRewards(G1Rewards):
    height_progress = RewTerm(func=su_mdp.pelvis_height_progress, weight=2.0)
    pelvis_upright = RewTerm(func=su_mdp.pelvis_upright, weight=1.0)
    torso_upright = RewTerm(
        func=su_mdp.torso_upright,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")},
    )
    standing_bonus = RewTerm(func=su_mdp.standing_bonus, weight=2.0)
    standing_still = RewTerm(func=su_mdp.standing_still_l2, weight=-0.5)
    # v2
    vertical_overspeed = RewTerm(func=su_mdp.vertical_overspeed_l2, weight=-4.0, params={"max_speed": 0.4})  # v3
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-4)
    arm_pose_standing = RewTerm(
        func=su_mdp.joint_deviation_l1_standing,
        weight=-0.3,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_shoulder_.*", ".*_elbow_pitch_joint", ".*_elbow_roll_joint"]
            )
        },
    )
    leg_pose_standing = RewTerm(
        func=su_mdp.joint_deviation_l1_standing,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )


@configclass
class TraceG1StandUpEnvCfg(G1RoughEnvCfg):
    rewards: StandUpRewards = StandUpRewards()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0

        # scenă: teren plat, robot complet, fără scaner
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.scene.robot = replace(G1_REALISTIC_CFG, prim_path="{ENV_REGEX_NS}/Robot")

        # fără comenzi de viteză
        self.commands.base_velocity = None
        self.observations.policy.velocity_commands = None
        self.observations.policy.height_scan = None
        self.curriculum.terrain_levels = None

        # recompense moștenite care nu au sens aici
        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.feet_air_time = None
        self.rewards.termination_penalty = None
        self.rewards.lin_vel_z_l2 = None
        self.rewards.ang_vel_xy_l2 = None
        self.rewards.flat_orientation_l2 = None  # înlocuit de pelvis_upright
        self.rewards.joint_deviation_arms = None  # brațele trebuie să împingă în sol
        self.rewards.joint_deviation_hip.weight = -0.05
        self.rewards.joint_deviation_torso.weight = -0.05
        # netezime pe toate articulațiile (nu doar picioare)
        self.rewards.action_rate_l2.weight = -0.03  # v3 (v2: -0.01)
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[".*"])
        self.rewards.dof_acc_l2.weight = -1.0e-7

        # terminări: doar expirarea timpului
        self.terminations.base_contact = None

        # evenimente
        self.events.reset_base = EventTerm(
            func=su_mdp.reset_fallen, mode="reset", params={"stand_prob": 0.1, "prone_prob": 0.7}  # v3: mai des pe burtă
        )
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (-0.3, 0.3), "velocity_range": (0.0, 0.0)},
        )
        self.events.push_robot = None
        self.events.base_external_force_torque = None
