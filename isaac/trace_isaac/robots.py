"""Configurații de robot TRACE.

`G1_REALISTIC_CFG` = G1 complet din Isaac Lab, dar cu limite de cuplu și viteză apropiate de robotul
Unitree G1 real (fișa tehnică / URDF Unitree). Configurația Isaac Lab permite 300 N·m pe toate
articulațiile picioarelor și brațelor, cu care politica de ridicare a învățat să „sară” în picioare.
"""
import copy


from isaaclab_assets import G1_CFG

# cuplu maxim [N·m] și viteză maximă [rad/s], după URDF-ul Unitree G1
LEG_EFFORT = {
    ".*_hip_yaw_joint": 88.0,
    ".*_hip_roll_joint": 139.0,
    ".*_hip_pitch_joint": 88.0,
    ".*_knee_joint": 139.0,
    "torso_joint": 88.0,
}
LEG_VELOCITY = {
    ".*_hip_yaw_joint": 32.0,
    ".*_hip_roll_joint": 20.0,
    ".*_hip_pitch_joint": 32.0,
    ".*_knee_joint": 20.0,
    "torso_joint": 32.0,
}
ARM_EFFORT = {
    ".*_shoulder_.*": 25.0,
    ".*_elbow_.*": 25.0,
    ".*_(zero|one|two|three|four|five|six)_joint": 5.0,
}
ARM_VELOCITY = {
    ".*_shoulder_.*": 37.0,
    ".*_elbow_.*": 37.0,
    ".*_(zero|one|two|three|four|five|six)_joint": 20.0,
}

# deepcopy: clone() e superficial și ar modifica actuatorii comuni cu G1_CFG / G1_MINIMAL_CFG (MultiMode)
G1_REALISTIC_CFG = copy.deepcopy(G1_CFG)
G1_REALISTIC_CFG.actuators["legs"].joint_effort_limit = LEG_EFFORT
G1_REALISTIC_CFG.actuators["legs"].joint_velocity_limit = LEG_VELOCITY
G1_REALISTIC_CFG.actuators["arms"].joint_effort_limit = ARM_EFFORT
G1_REALISTIC_CFG.actuators["arms"].joint_velocity_limit = ARM_VELOCITY
# gleznele rămân la 20 N·m (sub cei 50 N·m reali), ca în configurația Isaac Lab
