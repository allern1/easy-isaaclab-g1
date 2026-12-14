# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 2：在 Stage 1 的普通 PPO 任务上加入域随机化（Domain Randomization, DR）。

DR 的思路：训练时故意把仿真参数随机化，让策略见过足够多的"不同的物理世界"，
这样迁移到真机时对摩擦、质量、电机强度、扰动等差异不那么敏感。

在 Stage 1 的基础上只改了 ``events``：从 ``EventCfg`` 继承并新增：
  - startup 模式：摩擦力、躯干质量、电机刚度/阻尼（每个环境启动时随机一次）
  - interval 模式：每隔 8~12 秒随机推机器人一下
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ... import mdp
from .env_cfg import EventCfg, LocomitionEnvCfg


@configclass
class DREventCfg(EventCfg):
    """在基础 EventCfg（reset 事件）上叠加域随机化事件。"""

    # ---- startup：只在环境启动时随机一次（每个并行环境各自一份参数）----

    # 1) 摩擦系数 / 弹性随机化（机器人碰撞体材质）
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.6, 1.2),
            "dynamic_friction_range": (0.4, 1.0),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,  # 把随机材质分桶，减少材质数量提升性能
        },
    )

    # 2) 躯干质量随机化：在默认质量上乘一个 [1/1.2, 1.2] 的随机系数
    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (1 / 1.2, 1.2),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )

    # 3) 电机强度随机化：PD 控制器的刚度 kp 和阻尼 kd 各自缩放 ±20%
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # ---- interval：训练过程中每隔 8~12 秒随机推机器人一下 ----
    push_robot = EventTerm(
        func=mdp.push_robot,
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class LocomitionDREnvCfg(LocomitionEnvCfg):
    """Stage 2：Stage 1 + 域随机化（其余设置全部继承）。"""

    events: DREventCfg = DREventCfg()
