# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""自定义终止条件：机器人摔倒（躯干碰地）时提前结束 episode。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def bad_contact(
    env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """当指定身体部位的法向接触力超过 ``threshold`` 时判定为摔倒。

    Args:
        env: 环境实例。
        threshold: 接触力阈值 [N]，躯干碰地通常远大于 1N。
        sensor_cfg: 接触传感器配置（在 Events/Terminations 配置里指定要检查的 body）。

    Returns:
        形状为 ``(num_envs,)`` 的 bool tensor，True 表示该环境需要终止。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_normal_forces_w_history.torch
    return torch.any(
        torch.max(torch.linalg.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold,
        dim=1,
    )
