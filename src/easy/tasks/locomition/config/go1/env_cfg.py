# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1：普通 PPO 的最小可训练 G1 速度跟踪任务（平地行走）。

这一阶段只包含 "跑通训练" 需要的最少内容：
  - 场景：平地 + 宇树 G1（isaaclab_assets 自带资产）
  - 动作：关节位置增量控制（JointPositionActionCfg）
  - 观测：IMU 风格（角速度、重力投影）+ 指令 + 关节状态 + 上一帧动作
  - 奖励：速度跟踪 + 姿态/力矩/滑动等惩罚 + 迈步奖励
  - 终止：超时 / 躯干碰到地面
  - 事件：每个 episode 重置机器人到默认姿态

后续阶段都在这个文件的基础上用子类扩展：
  - env_cfg_dr.py           Stage 2：加域随机化（DR）
  - env_cfg_curriculum.py   Stage 3：加课程学习（Curriculum）
  - env_cfg_ts.py           Stage 4：加 teacher 特权观测（Teacher-Student 蒸馏）
"""

import math

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets import G1_MINIMAL_CFG

from easy.assets import EASY_ASSETS_DIR

from ... import mdp

##
# 物理后端预设
##


@configclass
class G1PhysicsCfg(PresetCfg):
    """物理后端预设：默认 Newton MJWarp（不需要 Isaac Sim，速度快）。

    也可以在命令行用 Hydra override 切换后端，例如 ``physics=isaacsim_physx``。
    """

    isaacsim_physx: PhysxCfg = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    ovphysx: OvPhysxCfg = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=95,  # 每个环境的接触约束上限
            nconmax=10,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        num_substeps=2,
        debug_mode=False,
        default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0),
    )
    default: NewtonCfg = newton_mjwarp


##
# 机器人资产
##

# 项目内置的 G1 USD 模型（自包含单文件，22MB，随项目走，不依赖 /tmp 缓存或网络）
G1_MINIMAL_USD_PATH = EASY_ASSETS_DIR / "unitree_g1" / "g1_minimal.usd"


def _g1_robot_cfg() -> ArticulationCfg:
    """构造 G1 机器人配置：优先用项目内 `src/easy/assets/data/unitree_g1/g1_minimal.usd`。

    如果本地文件不存在（比如被删了），就回退到 Isaac Lab 自带的 `G1_MINIMAL_CFG` 远程路径
    （首次使用会自动从 NVIDIA 资产服务器下载到 /tmp 缓存）。
    """
    cfg = replace(G1_MINIMAL_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    if G1_MINIMAL_USD_PATH.is_file():
        cfg = replace(cfg, spawn=replace(cfg.spawn, usd_path=str(G1_MINIMAL_USD_PATH)))
    return cfg


##
# 场景定义
##


@configclass
class LocomitionSceneCfg(InteractiveSceneCfg):
    """场景：平地 + G1 机器人 + 接触力传感器 + 天空光。"""

    # 地面（平面，无限大）
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    # 机器人：宇树 G1（G1_MINIMAL_CFG 是碰撞体更少的版本，仿真更快；USD 优先用项目内置文件）
    robot = _g1_robot_cfg()
    # 接触传感器：监测每个刚体的接触力，用于迈步奖励、滑动惩罚和摔倒检测
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        history_length=3,
        track_air_time=True,
    )
    # 灯光（不需要外部 HDR 资源，避免额外下载）
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0),
    )


##
# MDP 设置
##


@configclass
class CommandsCfg:
    """速度指令：随机采样 (vx, vy, wz)，每 10 秒重新采样一次。"""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,  # 2% 的环境指令为 0（要求站着不动）
        heading_command=False,  # 直接采样角速度指令，不用航向角
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 1.0),  # 前进速度 m/s
            lin_vel_y=(-0.3, 0.3),  # 侧向速度 m/s
            ang_vel_z=(-1.0, 1.0),  # 转向角速度 rad/s
        ),
    )


@configclass
class ActionsCfg:
    """动作：所有关节的目标位置（相对默认姿态的偏移，scale=0.5 缩放幅度）。

    scale=0.5 表示策略输出的 [-1, 1] 会被映射成相对默认姿态的 ±0.5 rad 偏移，
    再由 PD 控制器追踪这个目标位置。
    """

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],  # G1 的所有关节
        scale=0.5,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """观测：只包含真机上能得到的信息（IMU + 关节编码器 + 指令 + 上一帧动作）。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略观测组（学生 / 部署时用的也是这一组）。"""

        # IMU 风格：机体角速度、重力投影
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        # 当前速度指令 (vx, vy, wz)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        # 关节位置（相对默认姿态）与关节速度
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        # 上一帧动作
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True  # 训练时给观测加噪（模拟传感器噪声）
            self.concatenate_terms = True  # 所有项拼成一个向量

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """事件：episode 重置（Stage 2 会在子类里加入域随机化事件）。"""

    reset_robot = EventTerm(
        func=mdp.reset_robot,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-0.5, 0.5)},
            "joint_pos_scale_range": (1.0, 1.0),  # 关节角回到默认姿态
            "joint_vel_scale_range": (0.0, 0.0),  # 关节速度清零
        },
    )


@configclass
class RewardsCfg:
    """奖励配置：任务奖励（正）+ 各种惩罚（负）。"""

    # ---- 任务奖励 ----
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_biped,
        weight=0.75,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "threshold": 0.4,
        },
    )

    # ---- 惩罚 ----
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint"])},
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint"])},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_pitch_joint",
                    ".*_shoulder_roll_joint",
                    ".*_shoulder_yaw_joint",
                    ".*_elbow_pitch_joint",
                    ".*_elbow_roll_joint",
                ],
            )
        },
    )
    joint_deviation_fingers = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_five_joint",
                    ".*_three_joint",
                    ".*_six_joint",
                    ".*_four_joint",
                    ".*_zero_joint",
                    ".*_one_joint",
                    ".*_two_joint",
                ],
            )
        },
    )
    joint_deviation_torso = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="torso_joint")},
    )


@configclass
class TerminationsCfg:
    """终止条件：超时（正常结束）或躯干接触力过大（摔倒）。"""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.bad_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"), "threshold": 1.0},
    )


##
# 环境配置
##


@configclass
class LocomitionEnvCfg(ManagerBasedRLEnvCfg):
    """Stage 1：普通 PPO 的 G1 速度跟踪环境。"""

    # 仿真设置
    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=4, physics=G1PhysicsCfg())
    # 场景设置（4096 个并行环境；命令行 --num_envs 可覆盖）
    scene: LocomitionSceneCfg = LocomitionSceneCfg(num_envs=4096, env_spacing=2.5)
    # MDP 设置
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        """时间参数与传感器更新周期。"""
        # 策略每 4 个物理步决策一次：0.005 * 4 = 0.02s（50Hz）
        self.decimation = 4
        self.episode_length_s = 20.0
        # 渲染间隔与策略步一致
        self.sim.render_interval = self.decimation
        # 用地面材质作为仿真的默认物理材质
        self.sim.physics_material = self.scene.terrain.physics_material
        # 接触传感器每个物理步都更新
        self.scene.contact_forces.update_period = self.sim.dt
