# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 4：Teacher-Student（教师-学生）/ 策略蒸馏环境配置。

思路：
  1. Teacher 是一个看过"特权信息"的 PPO 策略：除了本体感知，还能看到真实基座线速度、
     双脚接触力这些真机上不容易测到的量。它学得更快、更稳。
  2. Student 只能看 policy 观测组（和真机部署时一样）。用 rsl_rl 的 Distillation
     算法让 Student 模仿 Teacher 的动作输出。
  3. 部署时只带 Student。

所以本文件在 Stage 3 的基础上只做了一件事：给观测配置增加 ``privileged`` 组。
Environment 本身完全复用 Stage 3（同样的奖励、DR、curriculum）。
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ... import mdp
from .env_cfg import ObservationsCfg
from .env_cfg_curriculum import LocomitionCurriculumEnvCfg


@configclass
class TeacherStudentObservationsCfg(ObservationsCfg):
    """在 Stage 1-3 的 ``policy`` 观测组之外，再加一组 teacher 专属的 ``privileged`` 观测。"""

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Teacher 观测组：学生拿不到的特权信息 + 完整的本体感知。"""

        # ---- 特权信息（真机难以直接测量）----
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        foot_contact_forces = ObsTerm(
            func=mdp.foot_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
        )
        # ---- 本体感知（与 policy 组相同）----
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False  # teacher 看干净的观测
            self.concatenate_terms = True

    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class LocomitionTeacherStudentEnvCfg(LocomitionCurriculumEnvCfg):
    """Stage 4：Stage 3 + privileged 观测组（供 teacher 使用）。"""

    observations: TeacherStudentObservationsCfg = TeacherStudentObservationsCfg()
