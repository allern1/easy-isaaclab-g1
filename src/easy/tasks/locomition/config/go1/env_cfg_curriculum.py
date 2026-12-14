# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 3：在 Stage 2（PPO + DR）基础上加入课程学习（Curriculum）。

课程学习的思路：不要一上来就让机器人追 1.0 m/s 的指令（很难学会，容易摔），
而是从低速 0.3 m/s 起步；训练过程中由 ``mdp.velocity_command_levels`` 根据
速度跟踪奖励自动决定什么时候把速度上限调高（或调低）。
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from ... import mdp
from .env_cfg_dr import LocomitionDREnvCfg


@configclass
class CurriculumCfg:
    """课程学习配置：目前只有一项——速度指令难度等级。"""

    velocity_levels = CurrTerm(
        func=mdp.velocity_command_levels,
        params={
            "command_name": "base_velocity",  # 改哪个指令项
            "reward_term_name": "track_lin_vel_xy",  # 用哪个奖励项判断学得好不好
            "min_vel_x": 0.3,  # 最低难度：最大前进速度 0.3 m/s
            "max_vel_x": 1.0,  # 最高难度：最大前进速度 1.0 m/s
            "step": 0.05,  # 每次升级/降级的幅度
            "up_threshold": 0.55,  # 平均跟踪奖励 > 0.55 时升级
            "down_threshold": 0.30,  # 平均跟踪奖励 < 0.30 时降级
        },
    )


@configclass
class LocomitionCurriculumEnvCfg(LocomitionDREnvCfg):
    """Stage 3：Stage 2 + 课程学习。"""

    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # 课程起点：前进速度指令范围收窄到 0~0.3 m/s，
        # 之后由 curriculum 里的 velocity_levels 根据表现逐步放宽到 1.0 m/s
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.3)
