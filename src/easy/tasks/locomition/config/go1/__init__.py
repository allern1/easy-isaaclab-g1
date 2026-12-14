# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 速度跟踪任务族：4 个递进阶段。

- Easy-Locomition-GO1              Stage 1：普通 PPO
- Easy-Locomition-GO1-DR           Stage 2：PPO + 域随机化
- Easy-Locomition-GO1-Curriculum   Stage 3：PPO + 域随机化 + 课程学习
- Easy-Locomition-GO1-TS           Stage 4：Teacher-Student（蒸馏）

每个阶段都是前一阶段的子类，只加新东西，不改旧配置，方便逐阶段对比学习。
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

# Stage 1：普通 PPO
gym.register(
    id="Easy-Locomition-GO1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:LocomitionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

# Stage 2：PPO + 域随机化
gym.register(
    id="Easy-Locomition-GO1-DR",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg_dr:LocomitionDREnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1DRPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

# Stage 3：PPO + 域随机化 + 课程学习
gym.register(
    id="Easy-Locomition-GO1-Curriculum",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg_curriculum:LocomitionCurriculumEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1CurriculumPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

# Stage 4：Teacher-Student
#   默认（rsl_rl_cfg_entry_point）是 Teacher PPO 配置；
#   蒸馏时用 --agent rsl_rl_distillation_cfg_entry_point --checkpoint <teacher.pt>
gym.register(
    id="Easy-Locomition-GO1-TS",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg_ts:LocomitionTeacherStudentEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1TeacherPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1DistillationRunnerCfg",
        "default_agent": "rsl_rl",
    },
)
