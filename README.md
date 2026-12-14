# easy

基于 Isaac Lab 3.0 的 Unitree G1 速度跟踪行走任务，按 4 个阶段递进实现：

| 阶段 | 任务 ID | 内容 | 环境配置 | 学习器配置 |
|---|---|---|---|---|
| Stage 1 | `Easy-Locomition-GO1` | 普通 PPO（最小可训练） | `config/go1/env_cfg.py` | `G1PPORunnerCfg` |
| Stage 2 | `Easy-Locomition-GO1-DR` | + 域随机化（DR） | `config/go1/env_cfg_dr.py` | `G1DRPPORunnerCfg` |
| Stage 3 | `Easy-Locomition-GO1-Curriculum` | + 课程学习（Curriculum） | `config/go1/env_cfg_curriculum.py` | `G1CurriculumPPORunnerCfg` |
| Stage 4 | `Easy-Locomition-GO1-TS` | + Teacher-Student 蒸馏 | `config/go1/env_cfg_ts.py` | `G1TeacherPPORunnerCfg` / `G1DistillationRunnerCfg` |

**完整的中文分步教程见 [TUTORIAL.md](TUTORIAL.md)**，里面逐项解释了 action、观测、奖励、DR、curriculum 和 teacher-student。

## 环境

这个项目使用已经装好的 Isaac Lab 3.0 环境 `/home/li/isaaclab_env`（不需要 `uv sync`，本项目已用 editable 方式注册在里面）：

```bash
source /home/li/isaaclab_env/bin/activate
cd /home/li/Downloads/pratice_work/easy
```

常用命令：

```bash
# 列出任务
isaaclab list_envs

# 不带策略跑一下环境，检查 reset/step 是否正常
isaaclab random_agent --task Easy-Locomition-GO1 --num_envs 16 --viz none

# Stage 1：普通 PPO
isaaclab train --rl_library rsl_rl --task Easy-Locomition-GO1 --num_envs 4096 --max_iterations 1500

# 播放最新 checkpoint（GUI 需要 kit 可视化器）
isaaclab play --rl_library rsl_rl --task Easy-Locomition-GO1 --checkpoint latest --viz kit

# 查看训练曲线
tensorboard --logdir logs/rsl_rl
```

各阶段完整命令、TensorBoard 指标与原理说明见 [TUTORIAL.md](TUTORIAL.md)。

## 项目结构

```
src/easy/tasks/locomition/
├── mdp/                          # 自定义 MDP 项
│   ├── rewards.py                #   速度跟踪、迈步、脚滑奖励
│   ├── observations.py           #   foot_contact_forces（teacher 特权观测）
│   ├── terminations.py           #   bad_contact（摔倒终止）
│   ├── events.py                 #   reset_robot、push_robot
│   └── curriculums.py            #   velocity_command_levels（课程学习）
└── config/go1/
    ├── env_cfg.py                # Stage 1：场景/动作/观测/奖励/终止/指令
    ├── env_cfg_dr.py             # Stage 2：+ 域随机化
    ├── env_cfg_curriculum.py     # Stage 3：+ 课程学习
    ├── env_cfg_ts.py             # Stage 4：+ privileged 观测组
    ├── __init__.py               # 4 个任务的 gym 注册
    └── agents/
        ├── rsl_rl_ppo_cfg.py     # PPO 学习器配置（Stage 1-4 teacher）
        └── rsl_rl_distillation_cfg.py  # Stage 4 学生蒸馏配置
```

## 机器人资产

机器人用的是 Isaac Lab 自带的 `isaaclab_assets.G1_MINIMAL_CFG` 配置（关节、PD 参数、初始姿态随包提供），
USD 模型文件放在项目内 `src/easy/assets/data/unitree_g1/g1_minimal.usd`（22MB，自包含单文件）。
`config/go1/env_cfg.py` 里的 `_g1_robot_cfg()` 优先加载本地文件，不依赖网络；文件缺失时回退到
Isaac Lab 默认的远程路径（首次会下载到 `/tmp` 缓存）。

> 该 USD 模型来自 NVIDIA Isaac / Omniverse 资产库，版权归 NVIDIA 所有，使用受 NVIDIA Omniverse License 约束；
> 本项目代码采用 BSD-3-Clause，但该资产文件不适用 BSD-3-Clause。

## 关于 GUI 可视化（`--viz kit`）

本机是 Ubuntu 26.04，Isaac Sim 需要 `libxml2.so.2`；同时要接受 EULA。跑 GUI 前设置：

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export LD_LIBRARY_PATH=/home/li/isaaclab_env/extralibs:$LD_LIBRARY_PATH
```

（`/home/li/run_isaaclab_gui.sh` 已经封装了这套环境变量；纯训练用 `--viz none` 不需要这些。）

## 关于物理后端

默认使用 **Newton MJWarp**（不需要启动 Isaac Sim，启动快）。也可以在命令行用 Hydra override 切换：

```bash
isaaclab train --rl_library rsl_rl --task Easy-Locomition-GO1 physics=isaacsim_physx
```
