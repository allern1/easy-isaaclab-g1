# 用 Unitree G1 一步一步学 Isaac Lab 3.0 强化学习

这份教程基于 `easy` 项目的 4 个递进任务，带你从"普通 PPO"一路走到"Teacher-Student 蒸馏"：

| 阶段 | 任务 ID | 在上一阶段基础上新增 | 环境配置文件 | 学习器配置 |
|---|---|---|---|---|
| 1 | `Easy-Locomition-GO1` | 普通 PPO（最小可训练） | `env_cfg.py` | `G1PPORunnerCfg` |
| 2 | `Easy-Locomition-GO1-DR` | 域随机化（Domain Randomization） | `env_cfg_dr.py` | `G1DRPPORunnerCfg` |
| 3 | `Easy-Locomition-GO1-Curriculum` | 课程学习（Curriculum） | `env_cfg_curriculum.py` | `G1CurriculumPPORunnerCfg` |
| 4 | `Easy-Locomition-GO1-TS` | Teacher-Student 蒸馏 | `env_cfg_ts.py` | `G1TeacherPPORunnerCfg` / `G1DistillationRunnerCfg` |

所有阶段用同一个机器人资产（宇树 G1，`isaaclab_assets.G1_MINIMAL_CFG`）和同一套奖励/终止/动作，
每个新阶段都是上一个阶段配置类的**子类**，只加新内容、不改旧内容——方便逐阶段对比。

---

## 0. 开始之前

### 0.1 环境

你已经装好了 Isaac Lab 3.0：主环境在 `/home/li/isaaclab_env`，本项目已经以 editable 方式注册进去。
**不要**在项目目录里跑 `uv sync`（会新建一个 `.venv` 并重装整套 isaaclab）。

```bash
source /home/li/isaaclab_env/bin/activate   # 确认提示符里 (isaaclab_env) 在前面
cd /home/li/Downloads/pratice_work/easy
isaaclab list_envs                          # 应该能看到 4 个 Easy-Locomition-GO1* 任务
```

> 小坑：`isaaclab` 命令行按 `VIRTUAL_ENV` > `CONDA_PREFIX` 的顺序找 Python。你的终端如果同时激活了
> `(isaaclab_env)` 和 `(base)` 没问题；如果只剩 `(base)`，它会误用 miniforge 的 Python 并报
> `No module named 'isaaclab'`。所以跑命令前确保 `(isaaclab_env)` 是激活状态。

### 0.2 目录结构

```
src/easy/assets/data/unitree_g1/g1_minimal.usd   # 项目内置的 G1 USD 模型（22MB，自包含单文件）
src/easy/tasks/locomition/
├── mdp/                          # 自定义 MDP 项（教程里会逐个讲）
│   ├── rewards.py                #   track_lin_vel_xy_yaw_frame_exp / track_ang_vel_z_world_exp
│   │                             #   feet_air_time_biped / feet_slide
│   ├── observations.py           #   foot_contact_forces（Stage 4 teacher 特权观测）
│   ├── terminations.py           #   bad_contact（摔倒终止）
│   ├── events.py                 #   reset_robot / push_robot
│   ├── curriculums.py            #   velocity_command_levels（Stage 3 课程学习）
│   └── __init__.pyi              #   mdp 包对外导出的名字（lazy_export 读它）
└── config/go1/
    ├── env_cfg.py                # Stage 1：基础环境
    ├── env_cfg_dr.py             # Stage 2：+ 域随机化
    ├── env_cfg_curriculum.py     # Stage 3：+ 课程学习
    ├── env_cfg_ts.py             # Stage 4：+ teacher 特权观测
    ├── __init__.py               # 4 个任务的 gym.register
    └── agents/
        ├── rsl_rl_ppo_cfg.py     # PPO 学习器（Stage 1-3 + Stage 4 teacher）
        └── rsl_rl_distillation_cfg.py  # Stage 4 学生蒸馏
```

### 0.3 管理式（Manager-based）环境速查

Isaac Lab 的管理式环境把强化学习要素拆成几个"管理器"，配置类里每个字段对应一个管理器：

| 配置字段 | 作用 | 本项目的类 |
|---|---|---|
| `scene` | 场景里的资产（地面、机器人、传感器、灯光） | `LocomitionSceneCfg` |
| `actions` | 动作空间：策略输出怎么变成关节控制 | `ActionsCfg` |
| `observations` | 观测空间：策略能看到什么 | `ObservationsCfg` |
| `commands` | 指令生成器（速度指令） | `CommandsCfg` |
| `rewards` | 奖励函数（每项有权重） | `RewardsCfg` |
| `terminations` | episode 终止条件 | `TerminationsCfg` |
| `events` | 随机事件（重置、域随机化、推力） | `EventCfg` / `DREventCfg` |
| `curriculum` | 课程学习（动态调难度） | `CurriculumCfg` |

每个 MDP 项都由一个函数 + 参数组成，例如 `RewTerm(func=mdp.feet_slide, weight=-0.1, params={...})`：
- `func` 可以是 `isaaclab.envs.mdp` 里的标准函数，也可以是本项目 `mdp/` 里自己写的函数；
- `weight` 是权重（正奖励 / 负惩罚）；
- `params` 会作为关键字参数传给函数（除了第一个参数 `env`）。

### 0.4 查看训练曲线

训练默认用 TensorBoard 记录到 `logs/rsl_rl/<experiment_name>/<时间戳>/`：

```bash
tensorboard --logdir logs/rsl_rl
# 浏览器打开 http://localhost:6006
```

---

## 1. Stage 1：普通 PPO（最小可训练）

**任务目标（速度跟踪）**：环境随机给机器人一个速度指令 `(vx, vy, wz)`（前进/侧移速度、转向角速度），
机器人在 20 秒的 episode 内尽量跟踪这个指令，同时保持站立不摔倒。

**机器人资产**：用的是 Isaac Lab 自带的 Unitree G1 配置 `G1_MINIMAL_CFG`（在
`isaaclab_assets/robots/unitree.py`，碰撞体更少的版本，仿真更快）。对应的 USD 模型已经拷到项目里：
`src/easy/assets/data/unitree_g1/g1_minimal.usd`（22MB，自包含单文件）。`env_cfg.py` 里的
`_g1_robot_cfg()` 优先加载这个本地文件，不依赖网络和 `/tmp` 缓存；文件不存在时自动回退到 Isaac Lab
默认的远程路径。

### 1.1 Action（动作）—— 怎么把策略输出变成控制

看 `config/go1/env_cfg.py` 里的 `ActionsCfg`：

```python
joint_pos = mdp.JointPositionActionCfg(
    asset_name="robot",
    joint_names=[".*"],          # G1 所有关节
    scale=0.5,                   # 动作缩放：[-1, 1] -> ±0.5 rad
    use_default_offset=True,     # 目标角 = 默认姿态 + scale * a
)
```

发生了什么：
1. 策略输出一个维度等于关节数的向量 `a`，每个元素在 `[-1, 1]`；
2. 动作项把它换算成**目标关节角** `q_target = q_default + 0.5 * a`；
3. 仿真里的 PD 控制器（G1 资产 `G1_CFG` 里的 `ImplicitActuatorCfg`，带 kp/kd 刚度阻尼）去追踪 `q_target`，输出关节力矩。

所以策略学的是"每个关节相对默认站姿往哪偏、偏多少"，而不是直接输出力矩——这是人形/足式机器人最常见的动作空间。

### 1.2 Observation（观测）

`ObservationsCfg.PolicyCfg`（观测组名字叫 `policy`），全部是"真机上能测到"的量：

| 观测项 | 函数 | 维度 | 含义 | 噪声 |
|---|---|---|---|---|
| `base_ang_vel` | `mdp.base_ang_vel` | 3 | 机体角速度（IMU 陀螺仪） | ±0.2 |
| `projected_gravity` | `mdp.projected_gravity` | 3 | 重力在机体系的投影（IMU 加速度计→姿态） | ±0.05 |
| `velocity_commands` | `mdp.generated_commands` | 3 | 速度指令 (vx, vy, wz) | 无 |
| `joint_pos` | `mdp.joint_pos_rel` | 关节数 | 关节角相对默认姿态的偏移 | ±0.01 |
| `joint_vel` | `mdp.joint_vel_rel` | 关节数 | 关节速度 | ±1.5 |
| `actions` | `mdp.last_action` | 关节数 | 上一帧动作（让策略知道自己的输出） | 无 |

注意：**故意没有放 base_lin_vel（基座线速度）**。真机上通常没有直接测基座线速度的传感器，
所以 policy 组不放它，留到 Stage 4 作为 teacher 的"特权信息"。
`enable_corruption = True` 表示训练时会给带 `noise` 的项加噪（模拟传感器噪声），
`play` 时 `play_mode()` 会自动把它关掉。

### 1.3 Command（指令）

```python
base_velocity = mdp.UniformVelocityCommandCfg(
    asset_name="robot",
    resampling_time_range=(10.0, 10.0),   # 每 10 秒重新采样指令
    rel_standing_envs=0.02,               # 2% 环境指令为 0（学站着不动）
    heading_command=False,
    ranges=mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(0.0, 1.0),   # 前进 0~1 m/s
        lin_vel_y=(-0.3, 0.3),  # 左右 ±0.3 m/s
        ang_vel_z=(-1.0, 1.0),  # 转向 ±1 rad/s
    ),
)
```

`mdp.generated_commands` 观测和奖励函数里的 `env.command_manager.get_command("base_velocity")`
拿到的都是这个指令项采样出来的 `(vx, vy, wz)`。

### 1.4 Reward（奖励）

`RewardsCfg` 里的每一项：

| 奖励项 | 权重 | 函数 | 作用 |
|---|---|---|---|
| `track_lin_vel_xy` | +1.0 | `mdp.track_lin_vel_xy_yaw_frame_exp` | 跟踪 xy 线速度指令，`exp(-误差²/std²)`，跟上时接近 1 |
| `track_ang_vel_z` | +1.0 | `mdp.track_ang_vel_z_world_exp` | 跟踪转向角速度指令 |
| `feet_air_time` | +0.75 | `mdp.feet_air_time_biped` | 单脚支撑时奖励另一只脚腾空（鼓励迈步） |
| `termination_penalty` | -200 | `mdp.is_terminated` | 摔倒提前结束的惩罚 |
| `lin_vel_z_l2` | -0.2 | `mdp.lin_vel_z_l2` | 惩罚竖直方向速度（别乱蹦） |
| `ang_vel_xy_l2` | -0.05 | `mdp.ang_vel_xy_l2` | 惩罚横滚/俯仰角速度（别晃） |
| `flat_orientation_l2` | -1.0 | `mdp.flat_orientation_l2` | 惩罚躯干倾斜（保持直立） |
| `dof_torques_l2` | -2e-6 | `mdp.joint_torques_l2` | 惩罚髋/膝力矩（省力、动作平滑） |
| `dof_acc_l2` | -1e-7 | `mdp.joint_acc_l2` | 惩罚髋/膝关节加速度 |
| `action_rate_l2` | -0.005 | `mdp.action_rate_l2` | 惩罚动作突变 |
| `feet_slide` | -0.1 | `mdp.feet_slide` | 惩罚脚着地时的滑动 |
| `dof_pos_limits` | -1.0 | `mdp.joint_pos_limits` | 惩罚踝关节超过软限位 |
| `joint_deviation_hip` | -0.1 | `mdp.joint_deviation_l1` | 惩罚髋 yaw/roll 偏离默认姿态（别内八/外八） |
| `joint_deviation_arms` | -0.1 | `mdp.joint_deviation_l1` | 惩罚手臂乱摆 |
| `joint_deviation_fingers` | -0.05 | `mdp.joint_deviation_l1` | 惩罚手指乱动 |
| `joint_deviation_torso` | -0.1 | `mdp.joint_deviation_l1` | 惩罚躯干关节偏离默认 |

自定义奖励在 `mdp/rewards.py` 里，可以对照注释看每个函数怎么用 `asset.data` 和 `env.command_manager`。
奖励管理器会自动把每项乘以 `weight` 和仿真步长 dt 再相加。

### 1.5 Termination 和 Event

- **Termination**：`time_out`（20 秒到了正常结束）+ `base_contact`（躯干 `torso_link` 接触力 > 1N，判定摔倒）。
- **Event**：`reset_robot`（`mode="reset"`）：每个 episode 开始时随机化根节点的 x/y 位置、yaw 朝向和初速度，
  关节角回到默认姿态（`joint_pos_scale_range=(1.0, 1.0)`）。实现在 `mdp/events.py`。

### 1.6 跑起来

先不带策略检查环境能否正常 step（几秒钟就出结果）：

```bash
isaaclab random_agent --task Easy-Locomition-GO1 --num_envs 16 --viz none
```

训练（4096 个并行环境，1500 轮；RTX 4090D 上大约 1~2 小时，想看效果可先用 `--num_envs 512 --max_iterations 100` 试）：

```bash
isaaclab train --rl_library rsl_rl --task Easy-Locomition-GO1 \
    --num_envs 4096 --max_iterations 1500
```

播放训练好的策略（GUI 需要 kit 可视化器；必须激活 isaaclab_env 并设置 `LD_LIBRARY_PATH` 那条已在
`run_isaaclab_gui.sh` 里处理过，可直接用）：

```bash
isaaclab play --rl_library rsl_rl --task Easy-Locomition-GO1 \
    --checkpoint latest --viz kit
```

### 1.7 你应该看什么

TensorBoard 里重点看：
- `Mean reward` / `Train/mean_reward`：整体上升
- `Episode_Reward/track_lin_vel_xy`：从 ~0.2 逐渐上升到 0.6+（跟踪越来越准）
- `Train/mean_episode_length`：从很小（经常摔）逐渐接近满 1000 步（20s / 0.02s = 1000）
- `Metrics/success_rate`：指令跟踪成功率

期望现象：训练初期机器人经常摔（episode 很短、reward 为负），几百轮后学会站立、小步前进，
最后能比较自然地跟踪速度指令行走。

### 1.8 动手练习

1. 把 `track_lin_vel_xy` 权重调成 0（只留角速度跟踪），观察曲线变化（会变成原地转圈）。
2. 把 `scale` 从 0.5 改成 0.25，看学得多快/步幅变化。
3. 把 `actions` 观测项删掉，比较训练曲线（提示：策略不知道自己上一帧输出了什么）。

---

## 2. Stage 2：域随机化（Domain Randomization, DR）

**为什么要 DR**：Stage 1 的策略是在一个"完美世界"里学的——摩擦永远是 1.0、质量精确、电机永远是额定参数。
真机上这些都有偏差，策略可能直接失效。DR 的做法是训练时**故意随机化这些参数**，
让策略在大量不同的物理参数下都能跑，从而更鲁棒。

看 `config/go1/env_cfg_dr.py`：它继承 Stage 1 的 `EventCfg`，只新增了 4 个事件：

| 事件 | 模式 | 随机化内容 |
|---|---|---|
| `physics_material` | startup | 机器人碰撞体材质：静摩擦 0.6~1.2、动摩擦 0.4~1.0、弹性 0~0.1（分 64 桶） |
| `base_mass` | startup | 躯干质量缩放 ±20%（log-uniform，乘在默认质量上） |
| `actuator_gains` | startup | PD 刚度 kp、阻尼 kd 各缩放 ±20% |
| `push_robot` | interval | 每隔 8~12 秒给根节点叠加随机速度（±0.5 m/s），模拟被推一下 |

- `startup`：环境启动时对每个并行环境随机一次，整个训练保持不变；
- `interval`：训练过程中周期性触发；
- 另外 Stage 1 观测项里的 `noise=Unoise(...)` 本身就是一种观测层面的随机化（传感器噪声）。

### 2.1 跑起来

```bash
isaaclab train --rl_library rsl_rl --task Easy-Locomition-GO1-DR \
    --num_envs 4096 --max_iterations 1500
```

（实验名是 `g1_dr`，日志在 `logs/rsl_rl/g1_dr/`，可以和 `g1_ppo` 在同一个 TensorBoard 里对比。）

### 2.2 看什么

- DR 让任务变难，所以**同样的轮数下 reward 通常比 Stage 1 低、学得慢一点，这是正常的**；
- 更重要的验证方法是：在 Stage 1 环境里播放 Stage 2 训练出来的策略，以及在 DR 环境里对比两者的成功率；
- 调 DR 范围的原则：**范围太窄起不到作用，范围太宽会学不动**（比如摩擦放到 0.1~2.0 就容易摔）。

### 2.3 动手练习

1. 把 `push_robot` 的 `velocity_range` 从 ±0.5 改到 ±1.0，观察训练稳定性和最终效果。
2. 把 `base_mass` 的范围从 ±20% 改到 ±50%，看还能不能学出来。

---

## 3. Stage 3：课程学习（Curriculum）

**为什么要 Curriculum**：Stage 1/2 的指令里前进速度最大 1.0 m/s。对刚开始学的策略来说这个速度太难，
往往还没学会走就被指令拖着摔；课程学习就像老师上课——**先学简单的（0.3 m/s），学好了再加快**。

### 3.1 实现：`mdp/curriculums.py::velocity_command_levels`

每次有环境 episode 结束（`_reset_idx` 里会先调 `curriculum_manager.compute`，再清零 reward 缓冲），
这个函数：

1. 读这批刚结束 episode 的平均跟踪奖励 `mean_reward`（`reward_manager._episode_sums["track_lin_vel_xy"] / max_episode_length_s`）；
2. 如果 `mean_reward > up_threshold (0.55)` → 把 `lin_vel_x` 上限提高 `step=0.05`；
3. 如果 `mean_reward < down_threshold (0.30)` → 把上限降低 `0.05`；
4. 把上限夹在 `[min_vel_x=0.3, max_vel_x=1.0]` 之间；
5. 返回 `{"max_lin_vel_x": ..., "mean_track_reward": ...}`，会记录到 TensorBoard。

### 3.2 配置：`config/go1/env_cfg_curriculum.py`

```python
@configclass
class CurriculumCfg:
    velocity_levels = CurrTerm(
        func=mdp.velocity_command_levels,
        params={
            "command_name": "base_velocity",
            "reward_term_name": "track_lin_vel_xy",
            "min_vel_x": 0.3, "max_vel_x": 1.0, "step": 0.05,
            "up_threshold": 0.55, "down_threshold": 0.30,
        },
    )

@configclass
class LocomitionCurriculumEnvCfg(LocomitionDREnvCfg):
    curriculum: CurriculumCfg = CurriculumCfg()
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.3)  # 从最简单的速度范围开始
```

同时 `G1CurriculumPPORunnerCfg` 把 `init_at_random_ep_len = False`，保证第一轮就是完整长度的 episode，
课程判断更稳定。

### 3.3 跑起来

```bash
isaaclab train --rl_library rsl_rl --task Easy-Locomition-GO1-Curriculum \
    --num_envs 4096 --max_iterations 1500
```

### 3.4 看什么

TensorBoard 里除了常规指标，重点看 `Curriculum/velocity_levels/max_lin_vel_x`：
- 初期稳定在 0.3 附近（还在学怎么慢走）；
- 随着跟踪能力提升，逐步阶梯式上升到 1.0（课程升到顶）。
- 如果它一直上不去，说明 `up_threshold` 太高或训练还不够；如果上去了又掉下来，说明当前速度还稳不住，属正常波动。

### 3.5 动手练习

1. 改 `up_threshold`（0.4 / 0.7）对比速度上限上升的快慢。
2. 把 `max_vel_x` 提到 1.5，看最终能不能学会 1.5 m/s。
3. 想一想：如果任务是"走崎岖地形"，课程应该改成随机化什么？（提示：参考 `terrain_levels_vel`）

---

## 4. Stage 4：Teacher-Student（教师-学生蒸馏）

**为什么需要**：Stage 1-3 的 policy 只用本体感知，但有些信息真机上很难测量（真实基座线速度、足底接触力）。
**Teacher-Student** 的做法是：

1. 先训练一个 **Teacher**（PPO）：它的观测是 `privileged` 组（本体感知 + 特权信息），所以学得更好；
2. 再训练一个 **Student**：它只看 `policy` 组（和真机部署一致，没有任何特权信息），
   用监督学习去模仿 Teacher 的动作输出：`loss = MSE(student_action, teacher_action)`；
3. 部署时只带 Student。

只是把同样的 `policy` 观测网络的 PPO 直接训练，和一个"看得到底牌"的 teacher 的差距，
就是蒸馏能让 student 学到的东西。

### 4.1 环境改动：`config/go1/env_cfg_ts.py`

在 Stage 3 基础上增加一个 `privileged` 观测组（`teacher` 用）：

| privileged 组额外项 | 函数 | 维度 | 说明 |
|---|---|---|---|
| `base_lin_vel` | `mdp.base_lin_vel` | 3 | 真实基座线速度（真机难测） |
| `foot_contact_forces` | `mdp.foot_contact_forces` | 2 | 双脚总接触力/100N（需要足底力传感器） |

其余项（`base_ang_vel`、`projected_gravity`、`velocity_commands`、`joint_pos`、`joint_vel`、`actions`）
和 policy 组相同。注意 `privileged` 组设了 `enable_corruption = False`（teacher 看干净信号）。

### 4.2 两个学习器配置

**Teacher（PPO）**：`agents/rsl_rl_ppo_cfg.py::G1TeacherPPORunnerCfg`

```python
obs_groups = {"actor": ["privileged"], "critic": ["privileged"]}   # actor/critic 都看特权观测
hidden_dims = [256, 128, 128]
experiment_name = "g1_teacher"
```

**Student（蒸馏）**：`agents/rsl_rl_distillation_cfg.py::G1DistillationRunnerCfg`

```python
obs_groups = {"student": ["policy"], "teacher": ["privileged"]}
student = RslRlMLPModelCfg(hidden_dims=[128, 128], ...)         # 学生网络可以更小
teacher = RslRlMLPModelCfg(hidden_dims=[256, 128, 128], ...)    # 必须和 Teacher 的 actor 结构一致！
algorithm = RslRlDistillationAlgorithmCfg(num_learning_epochs=2, learning_rate=1e-3, gradient_length=15)
```

> 关键点：蒸馏时 teacher 的网络是从 PPO 的 `actor_state_dict` 加载的（`rsl_rl` 的约定），
> 所以 `teacher` 的 `hidden_dims`、`activation`、观测组必须和训练 Teacher PPO 时 actor 的配置一致，
> 否则 `load_state_dict` 会报形状不匹配。

### 4.3 Step A：训练 Teacher

```bash
isaaclab train --rl_library rsl_rl --task Easy-Locomition-GO1-TS \
    --num_envs 4096 --max_iterations 1500
```

这个任务的默认 agent 配置（`rsl_rl_cfg_entry_point`）就是 `G1TeacherPPORunnerCfg`。
训练完成后，checkpoint 在 `logs/rsl_rl/g1_teacher/<时间戳>/model_<迭代数>.pt`（每 50 轮存一次，最后也会有 `model_1499.pt`）。

### 4.4 Step B：蒸馏训练 Student

用 `--agent rsl_rl_distillation_cfg_entry_point` 切换到蒸馏配置，并用 `--checkpoint` 指定 teacher 的 checkpoint：

```bash
isaaclab train --rl_library rsl_rl --task Easy-Locomition-GO1-TS \
    --agent rsl_rl_distillation_cfg_entry_point \
    --checkpoint logs/rsl_rl/g1_teacher/<时间戳>/model_1499.pt \
    --num_envs 4096 --max_iterations 300
```

- 蒸馏必须给 `--checkpoint`，否则会报 `Distillation training requires --checkpoint.`
- 终端会出现 `Mean behavior loss`（或 TensorBoard 里的 `Loss/behavior`）：这是 student 动作和 teacher 动作的 MSE，
  应该随着训练不断下降。
- 训练日志在 `logs/rsl_rl/g1_distill/<时间戳>/`，checkpoint 同样叫 `model_<迭代数>.pt`（里面同时保存 student 和 teacher 权重）。

### 4.5 Step C：播放 Student

```bash
isaaclab play --rl_library rsl_rl --task Easy-Locomition-GO1-TS \
    --agent rsl_rl_distillation_cfg_entry_point \
    --checkpoint logs/rsl_rl/g1_distill/<时间戳>/model_299.pt \
    --viz kit
```

`play` 用同一个蒸馏 agent 配置加载 checkpoint，`get_inference_policy()` 返回的是 student 网络；
它只看 `policy` 观测组。你可以对比一下 Teacher 和 Student 走路的表现差距。

### 4.6 动手练习

1. 把 privileged 组里的 `base_lin_vel` 删掉（只留接触力），重新训练 teacher + 蒸馏，看 student 最终效果。
2. 把 student 网络从 `[128, 128]` 缩小到 `[64, 64]`，看 behavior loss 收敛和最终走路质量。
3. 思考：为什么不能让 student 直接也看 privileged 观测？（提示：那就失去了蒸馏的意义，因为真机拿不到）

---

## 5. 常见问题排错

| 现象 | 原因 / 解决 |
|---|---|
| `No module named 'isaaclab'` | 只激活了 conda base，没激活 isaaclab_env。执行 `source /home/li/isaaclab_env/bin/activate` 并确认 `(isaaclab_env)` 在最前面 |
| `Distillation training requires --checkpoint.` | 蒸馏必须传 `--checkpoint <teacher model_*.pt>` |
| `load_state_dict` 形状不匹配 | teacher 的 hidden_dims/观测组和 PPO teacher 的 actor 不一致，改 `rsl_rl_distillation_cfg.py` |
| 训练一开始很慢 | 第一次运行要编译 Newton/Warp kernel（较慢）；G1 模型用的是项目内 `src/easy/assets/data/unitree_g1/g1_minimal.usd`，不依赖网络 |
| 训练曲线不上升 | 先确认用 `--viz none` 排除渲染问题；检查 TensorBoard 里 `Episode_Reward/*` 哪项异常；调小 `--num_envs` 或先跑 Stage 1 |
| `play --viz kit` 启动很慢（几分钟） | Kit/RTX 首次启动要编译 shader，属正常；训练用 `--viz none` 不会触发 RTX |
| 磁盘空间不足 | 实验日志/checkpoint 在 `logs/`（每个 run 几十 MB 起），定期清理不需要的 run |

## 6. 下一步可以学什么

- 把平地换成 `TerrainImporterCfg(terrain_type="generator")` + 地形课程（`terrain_levels_vel` 思路）；
- 观测里加高度扫描 `RayCasterCfg`（`height_scan`），让策略能看地形；
- 用 RSL-RL 的 symmetry（左右对称数据增强）加速人形训练；
- 导出策略：`isaaclab export --rl_library rsl_rl --task ... --checkpoint ...` 得到 ONNX / JIT 模型；
- 参考 Isaac Lab 自带的 `Isaac-Velocity-Flat-G1`（`isaaclab_tasks/core/velocity/config/g1/`）对照更完整的调参版本。
