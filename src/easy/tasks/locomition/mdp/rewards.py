# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""自定义奖励项：G1 速度跟踪行走任务用到的几个核心奖励。

这些函数都遵循 Isaac Lab 的 MDP 奖励函数签名：
    第 1 个参数是 env，其余参数在 RewardsCfg 里通过 ``params={...}`` 传入，
    返回值是形状为 ``(num_envs,)`` 的 tensor（每个环境一个标量）。
奖励管理器会自动乘以配置里的 ``weight`` 和仿真步长 dt。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def track_lin_vel_xy_yaw_frame_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """奖励机器人跟踪 xy 线速度指令（机体系、只对齐 yaw 的水平速度）。

    奖励 = exp(-||v_cmd_xy - v_body_xy||^2 / std^2)：
    完全跟上指令时约等于 1，偏差越大越接近 0。

    Args:
        env: 环境实例。
        std: 指数核的宽度（误差容忍度），单位 m/s。
        command_name: 指令项的名字（CommandsCfg 里的字段名）。
        asset_cfg: 机器人资产配置，默认取场景里的 "robot"。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # 世界系线速度先去掉 roll/pitch（只保留 yaw），再用四元数逆变换转到机体系
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w.torch), asset.data.root_lin_vel_w.torch[:, :3])
    command = env.command_manager.get_command(command_name)
    lin_vel_error = torch.sum(torch.square(command[:, :2] - vel_yaw[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """奖励机器人跟踪绕世界 z 轴的角速度（转向）指令。"""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    ang_vel_error = torch.square(command[:, 2] - asset.data.root_ang_vel_w.torch[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def feet_air_time_biped(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """奖励双足交替迈步（双足版本）。

    只有一只脚着地（单脚支撑）时，奖励另一只脚在空中的时间，最大奖励到 ``threshold`` 秒。
    如果速度指令接近 0（要求站着不动），不给迈步奖励。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    # 着地的脚看着地时间，离地的脚看腾空时间
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # 速度指令几乎为 0 时不算迈步
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_slide(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """惩罚脚着地时的水平滑动：接触状态 × 脚的水平速度。"""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    # 最近 3 个物理步里法向接触力 > 1N 就认为脚着地
    contacts = (
        contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
        > 1.0
    )
    body_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    return torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
