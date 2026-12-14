# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""自定义课程学习项（Step 3 使用）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def velocity_command_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str,
    reward_term_name: str,
    min_vel_x: float,
    max_vel_x: float,
    step: float = 0.05,
    up_threshold: float = 0.55,
    down_threshold: float = 0.30,
) -> dict[str, float]:
    """基于跟踪奖励的速度指令课程学习：走得稳就加快前进指令上限，走不好就退回简单难度。

    每次有环境 episode 结束（``_reset_idx`` 里 curriculum 在 reward 清零之前被调用）时，
    取这一批刚结束的 episode 的跟踪奖励均值：

    * 均值 > ``up_threshold``：把 ``lin_vel_x`` 上限提高 ``step``；
    * 均值 < ``down_threshold``：把上限降低 ``step``；
    * 其它情况保持不变。

    上限始终被夹在 ``[min_vel_x, max_vel_x]`` 之间。

    Returns:
        一个 dict，会被 CurriculumManager 记录到 TensorBoard（Curriculum/velocity_levels/...）。
        "max_lin_vel_x": 当前速度上限，"mean_track_reward": 触发这次调整的平均跟踪奖励。
    """
    command_term = env.command_manager.get_term(command_name)
    ranges = command_term.cfg.ranges

    # 确认 reward_term_name 配置存在（名字写错会在这里立刻报错，方便调试）
    env.reward_manager.get_term_cfg(reward_term_name)

    # RewardManager 在 episode 内累加的是 "加权奖励 × dt"，除以 episode 时长得到平均奖励/秒
    episode_sums = env.reward_manager._episode_sums[reward_term_name][env_ids]
    mean_reward = torch.mean(episode_sums).item() / env.max_episode_length_s

    current_max = ranges.lin_vel_x[1]
    new_max = current_max
    if mean_reward > up_threshold:
        new_max = min(max_vel_x, current_max + step)
    elif mean_reward < down_threshold:
        new_max = max(min_vel_x, current_max - step)
    ranges.lin_vel_x = (float(ranges.lin_vel_x[0]), float(new_max))

    return {"max_lin_vel_x": float(new_max), "mean_track_reward": float(mean_reward)}
