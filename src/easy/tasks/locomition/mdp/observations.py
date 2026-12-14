# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""自定义观测项：Step 4 里 teacher 的"特权观测"（学生/真机上拿不到的信息）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def foot_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """双脚的总接触力大小，单位换算成 100 N。

    接触力在真机上需要额外的足底力传感器才能测到，所以放进 teacher 的 privileged 观测组：
    teacher 看一眼就知道脚有没有踩实，学生只能从本体感知里"猜"。

    Returns:
        形状为 ``(num_envs, num_feet)`` 的 tensor。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    return torch.linalg.norm(forces, dim=-1) / 100.0
