# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""自定义事件项：episode 重置（reset 模式）和随机推搡（interval 模式）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

_ROT_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def reset_robot(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    joint_pos_scale_range: tuple[float, float],
    joint_vel_scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """重置机器人：随机化根节点位姿/速度，并把关节角按比例缩放回默认姿态附近。

    这是 ``mode="reset"`` 的事件：每个 episode 开始时对刚刚结束的 env（``env_ids``）调用。

    Args:
        env: 环境实例。
        env_ids: 需要重置的环境索引。
        pose_range: 根节点位置/姿态偏移范围，键为 x/y/z/roll/pitch/yaw（缺省键按 0 处理）。
        velocity_range: 根节点速度随机范围，键同上。
        joint_pos_scale_range: 关节角相对默认值的缩放范围，(1.0, 1.0) 表示精确回到默认关节角。
        joint_vel_scale_range: 关节速度相对默认值的缩放范围。
        asset_cfg: 机器人资产配置。
    """
    asset: Articulation = env.scene[asset_cfg.name]

    # --- 1) 根节点位姿 + 速度 ---
    default_root_pose = asset.data.default_root_pose.torch[env_ids]
    default_root_vel = asset.data.default_root_vel.torch[env_ids]

    rand = math_utils.sample_uniform_from_ranges(
        pose_range, _ROT_KEYS, default_root_pose.shape[0], device=asset.device
    )
    positions = default_root_pose[:, 0:3] + env.scene.env_origins[env_ids] + rand[:, 0:3]
    orient_delta = math_utils.quat_from_euler_xyz(rand[:, 3], rand[:, 4], rand[:, 5])
    orientations = math_utils.quat_mul(default_root_pose[:, 3:7], orient_delta)

    rand = math_utils.sample_uniform_from_ranges(
        velocity_range, _ROT_KEYS, default_root_pose.shape[0], device=asset.device
    )
    velocities = default_root_vel + rand

    asset.write_root_pose_to_sim_index(root_pose=torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=velocities, env_ids=env_ids)

    # --- 2) 关节位置/速度 ---
    # 当 env_ids 和 joint_ids 都是 tensor 索引时，需要把 env_ids 变成列向量广播
    iter_env_ids = (
        env_ids[:, None] if not isinstance(env_ids, slice) and asset_cfg.joint_ids != slice(None) else env_ids
    )
    joint_pos = asset.data.default_joint_pos.torch[iter_env_ids, asset_cfg.joint_ids].clone()
    joint_vel = asset.data.default_joint_vel.torch[iter_env_ids, asset_cfg.joint_ids].clone()

    joint_pos *= math_utils.sample_uniform(*joint_pos_scale_range, joint_pos.shape, joint_pos.device)
    joint_vel *= math_utils.sample_uniform(*joint_vel_scale_range, joint_vel.shape, joint_vel.device)

    # 夹到关节限位内
    limits = asset.data.soft_joint_pos_limits.torch[iter_env_ids, asset_cfg.joint_ids]
    joint_pos = joint_pos.clamp_(limits[..., 0], limits[..., 1])
    vel_limits = asset.data.soft_joint_vel_limits.torch[iter_env_ids, asset_cfg.joint_ids]
    joint_vel = joint_vel.clamp_(-vel_limits, vel_limits)

    asset.write_joint_position_to_sim_index(position=joint_pos, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=joint_vel, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)


def push_robot(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """随机推机器人一下：直接给根节点叠加一个随机速度增量（``mode="interval"`` 事件）。

    用来模拟行走过程中被撞、踩空等扰动，让策略学会在推力下保持平衡。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    vel_w = asset.data.root_vel_w.torch[env_ids]
    vel_w = vel_w + math_utils.sample_uniform_from_ranges(
        velocity_range, _ROT_KEYS, vel_w.shape[:-1], device=asset.device
    )
    asset.write_root_velocity_to_sim_index(root_velocity=vel_w, env_ids=env_ids)
