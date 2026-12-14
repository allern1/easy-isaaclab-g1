# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1-4 的 RSL-RL PPO 学习器配置。

- G1PPORunnerCfg            Stage 1：普通 PPO
- G1DRPPORunnerCfg          Stage 2：PPO + 域随机化（同一套网络，只换实验名）
- G1CurriculumPPORunnerCfg  Stage 3：PPO + 域随机化 + 课程学习
- G1TeacherPPORunnerCfg     Stage 4：Teacher PPO（观测组换成 privileged）
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class G1PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24  # 每次更新每个环境采样 24 步
    max_iterations = 1500  # 训练迭代数（4096 环境大约需要几小时，可先 --max_iterations 调小试跑）
    save_interval = 50  # 每 50 轮存一次 checkpoint
    experiment_name = "g1_ppo"
    # actor 和 critic 都只看 policy 观测组
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1DRPPORunnerCfg(G1PPORunnerCfg):
    """Stage 2：网络和超参不变，只换一个实验名方便区分日志。"""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_dr"


@configclass
class G1CurriculumPPORunnerCfg(G1PPORunnerCfg):
    """Stage 3：PPO + 课程学习。"""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_curriculum"
        # 课程学习根据"完整 episode 的平均奖励"调整难度，所以让 episode 长度从头就是完整的
        self.init_at_random_ep_len = False


@configclass
class G1TeacherPPORunnerCfg(G1PPORunnerCfg):
    """Stage 4：Teacher PPO —— actor 和 critic 都改用 privileged 观测组。"""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_teacher"
        self.obs_groups = {"actor": ["privileged"], "critic": ["privileged"]}
