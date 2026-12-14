# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 4：Student（学生）的 RSL-RL 蒸馏配置。

用法（先用 G1TeacherPPORunnerCfg 训练 teacher 得到 checkpoint，再蒸馏）::

    isaaclab train --rl_library rsl_rl --task Easy-Locomition-GO1-TS \\
        --agent rsl_rl_distillation_cfg_entry_point \\
        --checkpoint logs/rsl_rl/g1_teacher/<run>/model_<iter>.pt

要点：
  - student 只看 policy 观测组（真机可测），teacher 看 privileged 观测组（特权信息）
  - teacher 网络结构必须和训练 teacher PPO 时的 actor 完全一致：
    hidden_dims=[256,128,128] + elu + 同样的 Gaussian 输出分布
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlMLPModelCfg


@configclass
class G1DistillationRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 300  # 蒸馏一般几十到几百轮就够
    save_interval = 50
    experiment_name = "g1_distill"
    # 学生用 policy 观测组，教师用 privileged 观测组
    obs_groups = {"student": ["policy"], "teacher": ["privileged"]}
    student = RslRlMLPModelCfg(
        hidden_dims=[128, 128],  # 学生网络可以更小
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],  # 必须和 teacher PPO 的 actor 结构一致
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        # num_learning_epochs * num_steps_per_env = 2 * 24 = 48，需被 gradient_length 整除
        gradient_length=16,
    )
