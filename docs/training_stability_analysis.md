# 不可微神经网络强化学习系统 —— 训练稳定性根因分析

> 评审目的：在方案评审前梳理训练流程、奖励设计、策略更新路径与不可微环节的处理方式，定位收敛慢、波动大、复现差的根因。

---

## 一、系统架构与训练流程梳理

### 1.1 两阶段流水线

系统设计上分为两个完全独立的阶段，由 FastAPI 分别调度：

| 阶段 | 入口 | 核心模块 | 输出 |
|------|------|----------|------|
| PPO 训练 | [training_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py) | [PPOAgent](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L83) + [DifferentiableNetwork](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L252) | 可微策略网络权重 (`.pt`) |
| 遗传搜索 | [genetic_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py) | [GeneticAlgorithm](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L282) + [WeightGenerator](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L88) + [NonDifferentiableNetwork](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L182) | 24 个整数种子 (4×6) |

### 1.2 PPO 训练数据流

```
gym.make("LunarLander-v2")
        │
        ▼
[normalize_state]  ← 运行时 Welford 统计 (ppo_agent.py:181-202)
        │
        ▼
[DifferentiableAttentionLayer ×2]  ← softmax(T=1.0→0.01) 替代 argmax
        │   network.py:162  weights = softmax(attention / temperature)
        │   network.py:168  r = bmm(weights, v)           ← 可微软选择
        ▼
[layer2_proj: Linear(72→6)] → [output_layer: Linear(6→4)]
        │
        ▼
Categorical(logits) → sample action
        │
        ▼
env.step(action) → reward (LunarLander 原生奖励，无任何 shaping)
        │
        ▼
Trajectory 累积 (states/actions/rewards/log_probs/values/dones)
        │
        ▼  每 2048 步触发 update
[compute_gae]  (ppo_agent.py:237-268)
        │
        ▼
[update]  (ppo_agent.py:270-378)
   ├── policy_loss = -min(ratio·A, clip(ratio)·A)     PPO clip ε=0.2
   ├── value_loss  = MSE(V, returns)
   ├── entropy     = -entropy_coef · H(π)
   ├── reg_loss    = coef·Σ MSE(param_policy, param_target)  ← ⚠️ 见根因1
   └── anneal_temperature(0.995, 0.01)                ← ⚠️ 见根因3
```

关键参数（来自 [config.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/config.py#L27-L49) 与 [requests.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/schemas/requests.py#L8-L19)）：

| 参数 | 值 | 说明 |
|------|----|------|
| `learning_rate` | 3e-4 | Adam |
| `gamma` | 0.99 | |
| `gae_lambda` | 0.95 | |
| `epsilon` | 0.2 | PPO clip |
| `ppo_epochs` | 10 | 每次更新 10 轮 |
| `batch_size` | 64 | |
| `update_interval` | 2048 步 | |
| `initial_temperature` | 1.0 | |
| `temperature_decay` | 0.995 | 每次 update 后乘 |
| `min_temperature` | 0.01 | |
| `regularization_coef` | 0.1 | |
| `max_grad_norm` | 0.5 | |

### 1.3 不可微环节的处理方式

原始不可微网络（[network.py:25-114](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L25-L114)）的核心不可微算子有两处：

1. **`argmax`**（[network.py:97](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L97)）：`idx = attention.argmax(dim=-1)` 产生离散索引
2. **`torch.gather`（即 v[idx]）**（[network.py:106](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L106)）：硬索引选择

可微近似（[network.py:117-179](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L117-L179)）的处理：

```python
# network.py:162-168
weights = F.softmax(attention / self.temperature, dim=-1)  # 替代 argmax
r = torch.bmm(weights, v)                                   # 替代 gather
```

即使用 **Softmax 温度退火**（Gumbel-Softmax 的确定性变体）逼近 argmax。温度从 1.0 按 0.995 衰减至 0.01。

### 1.4 奖励设计

奖励完全使用 LunarLander-v2 环境原生 reward，**无任何 reward shaping、clipping 或 normalization**：

- [ppo_agent.py:429](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L429)：`trajectory.rewards.append(reward)` 直接入队
- LunarLander 原生 reward 范围约 [-300, +300]，各分量（着陆距离、速度、姿态、腿接触）量纲不同
- 优势归一化仅在 update 内做（[ppo_agent.py:295](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L295)）：`advantages = (advantages - mean) / (std + 1e-8)`

### 1.5 遗传搜索数据流

```
Individual(4×6 seeds)
    │
    ▼
WeightGenerator.generate_weights_from_individual()
    │  genetic_algorithm.py:189-253
    ├── 每行: LCG(seed, a, b) → raw ints → [-2^30, 2^30) → /max_abs → [-1,1]
    ├── 加权融合: col0=[0.4,0.3,0.2,0.1], col1-3=col0×[0.1,0.01,0.001]
    └── seed=0 时跳过该种子
    │
    ▼
apply_weights_to_network(NonDifferentiableNetwork)  ← 直接 load_state_dict
    │
    ▼
env 交互 (argmax 策略，无采样) → 5 回合平均 reward = fitness
```

**关键发现：PPO 训练与遗传搜索之间没有任何数据通路。** PPO 产出的 `.pt` 模型不会被遗传算法消费；遗传算法找到的种子也不会回灌给 PPO 作为 target network。

---

## 二、三大根因分析

### 根因 #1：正则化目标是随机初始化的不可微网络，权重 MSE 压倒策略梯度，直接对抗学习

**严重度：🔴 致命 —— 这是收敛慢和波动大的首要原因**

#### 证据链

1. **目标网络用随机权重创建，从未被训练或更新**

   [training_service.py:113-118](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L113-L118)：
   ```python
   # 创建目标网络（不可微版本）用于正则化
   target_network = NonDifferentiableNetwork(
       state_dim=state_dim,
       action_dim=action_dim
   )  # ← 默认 PyTorch Kaiming 初始化，权重从未被训练
   agent.set_target_network(target_network)
   ```

   [ppo_agent.py:380-385](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L380-L385)：
   ```python
   def set_target_network(self, target_network):
       self.target_network = target_network.to(self.device)
       self.target_network.eval()
       for param in self.target_network.parameters():
           param.requires_grad = False  # ← 永久冻结
   ```

   该 target_network 在整个训练生命周期中 **权重保持初始化随机值不变**，且 PPO 保存的 checkpoint 也不包含它。

2. **正则化损失直接 MSE 匹配所有参数（含偏置），且量级远大于策略损失**

   [network.py:328-337](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L328-L337)：
   ```python
   def get_regularization_loss(self, target_network):
       loss = torch.tensor(0.0, device=...)
       for (name1, param1), (name2, param2) in zip(
           self.named_parameters(), target_network.named_parameters()
       ):
           loss += F.mse_loss(param1, param2.detach())  # ← 按参数求和
       return loss
   ```

   量级估算：
   - 可微网络用 Kaiming 初始化，权重标准差 ~`1/sqrt(fan_in)` ≈ 0.2~0.35
   - 目标网络同样是 Kaiming 随机初始化
   - 两个独立随机初始化的网络之间逐参数 MSE 期望值约 `E[(W1-W2)²] = Var(W1) + Var(W2)` ≈ 0.1~0.25
   - 共有 12 个参数张量（layer1×4 + layer2×4 + proj×2 + out×2），求和后 reg_loss ≈ 1.2~3.0
   - 乘以 `regularization_coef=0.1` → 正则项贡献 ≈ 0.12~0.30
   - 而训练初期 advantages 归一化后均值为 0，PPO policy_loss ≈ 0（理论上），熵项 ≈ -0.01×1.4 ≈ -0.014
   - **正则化损失比策略梯度信号大 1~2 个数量级**

3. **正则化方向与奖励最大化目标无关**

   README 描述意图（[README.md:301](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/README.md#L301)）是："使用 PPO 算法训练一个以下不可微网络的可微版本并**使用正则化逐渐接近不可微版本**"。

   但实际逻辑是：让可微网络的权重去逼近一个 **随机不可微网络** 的权重。这等价于在策略梯度的反方向施加一个巨大的随机漂移力。

4. **权重匹配在数学上就是错误目标**

   即使目标网络是有意义的（如 GA 找到的好权重），`MSE(param_diff, param_non_diff)` 也是在匹配 **权重** 而非 **行为**。但可微网络用 softmax+bmm、不可微网络用 argmax+gather，**同一组权重在两种计算图下产生完全不同的输出**。权重相同 ≠ 行为相同。正则化应在输出空间做（知识蒸馏 KL 散度），而非参数空间。

#### 症状映射

| 症状 | 机理 |
|------|------|
| 收敛慢 | 梯度被正则项主导，策略信息被淹没 |
| 波动大 | 随机目标网络的梯度方向与 advantage 方向随机冲突，导致每个 batch 的有效梯度方向剧烈变化 |
| 无法过 200 分 | 策略始终被拉向随机初始化点，相当于在最优策略方向上施加了强 L2 回拉 |

---

### 根因 #2：全链路零随机种子控制，训练/评估/遗传搜索完全不可复现

**严重度：🔴 致命 —— 这是结果复现差的直接原因，同时放大了根因 #1 的波动**

#### 证据链

1. **PPO 训练链路无任何种子设置**

   [training_service.py:94](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L94)：
   ```python
   env = gym.make(task.config.env_name)  # ← 无 env.reset(seed=...)
   ```

   全程搜索 `manual_seed`、`np.random.seed`、`random.seed`、`torch.manual_seed` —— **零命中**（见 Grep 搜索结果，所有 "seed" 关键字仅出现在 GA 个体的 24 个整数种子语境中，与 RNG 种子无关）。

2. **PPO 更新内部使用非确定性 shuffle**

   [ppo_agent.py:308](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L308)：
   ```python
   for _ in range(self.ppo_epochs):
       np.random.shuffle(indices)  # ← 无种子，每次顺序不同
   ```

3. **动作采样使用 Categorical.sample()**

   [ppo_agent.py:231](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L231)：
   ```python
   action = dist.sample().item()  # ← 依赖 PyTorch 全局 RNG 状态
   ```

4. **遗传算法全程使用 `random` 模块且无种子**

   [genetic_algorithm.py:377-387](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L377-L387)（变异）：
   ```python
   mutation_type = random.random()
   row = random.randint(0, 3)
   col = random.randint(0, 5)
   seeds[row, col] = random.randint(...)
   ```

   [genetic_algorithm.py:407-408](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L407-L408)（交叉）：
   ```python
   num_rows_to_swap = random.randint(1, 2)
   rows_to_swap = random.sample(range(4), num_rows_to_swap)
   ```

   [genetic_algorithm.py:425-426](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L425-L426)（锦标赛选择）：
   ```python
   competitors = random.sample(self.population, tournament_size)
   ```

   [genetic_algorithm.py:50](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L50)（种群初始化）：
   ```python
   seeds = np.random.randint(seed_range[0], seed_range[1], size=(4, 6))
   ```

5. **状态归一化统计量依赖轨迹顺序**

   [ppo_agent.py:192-200](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L192-L200)：
   ```python
   if update_stats:
       self.state_count += 1
       delta = state - self.state_mean
       self.state_mean += delta / self.state_count
       self.state_std = np.sqrt(...)
   ```
   归一化统计量由访问顺序决定，无种子 → 不同运行的归一化不同 → 相同策略网络在不同运行中看到不同输入分布。

6. **遗传搜索的 fitness 评估仅用 5 个无种子回合**

   [requests.py:32](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/schemas/requests.py#L32) 默认 `evaluation_episodes=5`；[genetic_service.py:133-152](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L133-L152) 每次 `env.reset()` 无种子。LunarLander 单回合 reward 方差极大（-500~+300），5 回合均值的标准误 ≈ σ/√5 ≈ 60~80 分，足以让 GA 选择被噪声主导。

#### 症状映射

| 症状 | 机理 |
|------|------|
| 复现差 | 同一份配置、同一份代码，两次运行结果完全不同 |
| 波动大 | env 初始状态不同 → 不同的 state 分布 → 不同的归一化统计 → 非平稳输入 |
| 评审风险 | 无法给出置信区间，无法做 ablation，无法证明某组超参更好 |

---

### 根因 #3：温度退火制造梯度消失+非平稳 MDP，且 PPO→不可微网络的迁移路径完全断裂

**严重度：🟠 高 —— 这是训练后期崩溃、无法真正逼近不可微版本的核心原因**

#### 证据链

1. **温度按 update 次数衰减，梯度在低温下消失**

   [network.py:162](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L162)：
   ```python
   weights = F.softmax(attention / self.temperature, dim=-1)
   ```

   Softmax 的 Jacobian：`∂p_i/∂z_j = p_i(δ_ij - p_j) / T`

   - 当 T = 1.0：p 分布平坦，梯度幅度 ~O(1)
   - 当 T → 0.01：p 接近 one-hot，`p_selected·(1-p_selected) → 0`，**梯度消失**
   - 温度每 update 一次乘 0.995：经过 N 次 update 后 T = 1.0×0.995ᴺ
   - T=0.01 时需要 N ≈ ln(0.01)/ln(0.995) ≈ 920 次 update ≈ 920×2048 ≈ 188 万步 ≈ 1880+ 回合
   - 在此之前梯度就已严重衰减，q1/k1/q2/k2 线性层（注意力的"投影头"）在训练中后期几乎收不到梯度

   退火代码在 [ppo_agent.py:367-370](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L367-L370)：
   ```python
   new_temp = self.policy_net.anneal_temperature(
       self.temperature_decay, self.min_temperature
   )
   ```

2. **两层共享同一温度，且退火节奏不可调**

   [network.py:312-316](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L312-L316)：
   ```python
   def set_temperature(self, temperature):
       self.temperature = max(temperature, 1e-6)
       self.layer1.set_temperature(self.temperature)
       self.layer2.set_temperature(self.temperature)  # ← 两层同步退火
   ```
   第二层输入维度 24、输出维度 6，与第一层（8→24）的注意力 pattern 复杂度不同，但被迫同步退火。

3. **退火绑定在 update 次数而非学习进度上**

   温度衰减仅发生在 `update()` 末尾（每 2048 步一次），与策略是否已经学好、advantage 是否下降无关。这制造了 **非平稳 MDP**：同一 (s, a) 在第 100 回合和第 500 回合的价值估计完全不同（因为网络内部计算方式变了），价值网络 V(s) 在追逐一个移动目标。

4. **PPO 到不可微网络的迁移路径断裂**

   整个系统中，PPO 训练产出的可微网络权重从不被注入不可微网络用于评估或遗传搜索：

   - PPO 保存路径：[training_service.py:146-149](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L146-L149) 存为 `models/ppo_{task_id}.pt`
   - 遗传搜索创建网络：[genetic_service.py:112-116](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L112-L116) 用的是 `NonDifferentiableNetwork(state_dim=..., action_dim=...)` 全新随机网络
   - 遗传搜索的 fitness 完全由 LCG 生成的随机权重决定，**与 PPO 训练结果无关**

   这意味着 README 中描述的"先 PPO 训练可微版本 → 再用遗传算法逼近不可微版本权重"的两阶段流水线在代码中是 **断裂** 的。第二阶段不是在第一阶段基础上做权重搜索，而是独立地在 24 维整数种子空间中做盲搜。

5. **无 straight-through estimator (STE) 或 Gumbel-Softmax 重参数化**

   当前的软选择 `softmax(z/T)@v` 在 T→0 时数学上趋近 one-hot，但梯度同时消失，是标准的训练不稳定来源。工业界常用的做法是：
   - 前向用 hard（argmax+gather），反向用 soft（softmax 梯度）即 STE
   - 或用 Gumbel-Softmax 带噪声的可微采样

   代码中两种都没实现。

#### 症状映射

| 症状 | 机理 |
|------|------|
| 收敛慢（中后期尤甚） | 低温下注意力层梯度消失，q1/k1/q2/k2 参数冻结，只有输出层还在学习 |
| 训练曲线后期回落 | 温度降到临界点后策略功能类突变（软→硬），之前学好的软注意力权重在硬模式下失效 |
| 可微→不可微迁移无依据 | 没有任何机制验证"可微网络在 T=0 时等价于不可微网络"，因为 T 从未真正到 0，且权重正则目标是错的（根因#1） |

---

## 三、数据流全景图与问题定位

```
                         ┌─────────────────────────────────────────┐
                         │            PPO 训练阶段                  │
                         │                                         │
  LunarLander-v2 ──state──▶ normalize_state (无种子 Welford)       │
                         │       │                                 │
                         │       ▼                                 │
                         │  DifferentiableNetwork                  │
                         │  ├── layer1: softmax(z/T)@v  T:1→0.01  │
                         │  ├── layer2: softmax(z/T)@v  T:1→0.01  │
                         │  ├── proj                                │
                         │  └── output                              │
                         │       │                                 │
                         │       ▼                                 │
                         │  Categorical.sample() (无种子)           │
                         │       │                                 │
                         │       ▼                                 │
                         │  Trajectory (2048步)                     │
                         │       │                                 │
                         │       ▼                                 │
                         │  update():                              │
                         │  ├── GAE (λ=0.95)                       │
                         │  ├── 10 epochs × np.random.shuffle (无种)│
                         │  ├── policy_loss + value_loss + entropy │
                         │  ├── reg_loss = 0.1×MSE(policy, 🔴RANDOM)│
                         │  └── temperature *= 0.995 🟡梯度消失     │
                         │       │                                 │
                         │       ▼                                 │
                         │  保存 ppo_{id}.pt                        │
                         └───────────────┬─────────────────────────┘
                                         │
                    ❌ 无连接（模型不被消费）  │
                                         ▼
                         ┌─────────────────────────────────────────┐
                         │           遗传搜索阶段                    │
                         │                                         │
                         │  NonDifferentiableNetwork (🔴全新随机)   │
                         │       ▲                                 │
                         │       │ apply_weights_from_individual    │
                         │       │                                 │
                         │  WeightGenerator (LCG→[-1,1])           │
                         │       ▲                                 │
                         │       │                                 │
                         │  Population(50) ──mutate/crossover(🟡无种)│
                         │       │                                 │
                         │       ▼                                 │
                         │  evaluate: 5 episodes (🔴无种子env)      │
                         │       │                                 │
                         │       ▼                                 │
                         │  best individual (24 seeds)             │
                         └─────────────────────────────────────────┘
```

图例：🔴 致命问题  🟡 高风险问题

---

## 四、修复建议（按优先级排序）

### P0：修正正则化目标

1. **删除或重构** `reg_loss = MSE(param_policy, param_target_random)`，当前实现有害。
2. 若目标是"可微逼近不可微"，应改为 **输出空间蒸馏**：
   - 先用 GA 或其他方式得到一个表现合格的不可微网络（或使用 PPO 训练后的权重直接拷贝到不可微结构中）
   - 冻结该不可微网络作为 teacher，训练可微网络时加 `KL(π_soft(·|s) ‖ π_hard(·|s))` 作为蒸馏损失
3. 若要保留参数级正则化，应等到 GA 阶段产出最优种子后，用 [WeightGenerator](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L88) 反解出网络权重作为 target，而非用 `NonDifferentiableNetwork()` 默认初始化。

### P0：全链路种子控制

在训练/搜索入口统一设置：

```python
def set_global_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # env.reset(seed=seed) 在每个 episode reset 时传入
```

并在 `TrainingStartRequest` 和 `GeneticStartRequest` 中增加 `seed: Optional[int] = None` 字段，评估时 `env.reset(seed=...)` 也要传入。

### P1：修复温度退火机制

1. 改用 **Stein Variational / STE** 思路：前向硬（argmax+gather），反向软（softmax 梯度），这样 T→0 时前向已离散但梯度仍可流通。
2. 或将温度衰减与 **value loss 或 reward 平台期** 挂钩（自适应退火），而非固定按 update 次数乘 0.995。
3. 两层使用 **独立温度**，第一层和第二层退火节奏分开调。
4. 若坚持软退火，`min_temperature` 应设为如 0.1~0.3 而非 0.01，避免进入梯度消失区。

### P1：打通两阶段流水线

- GA 搜索应从 PPO 训练出的权重出发：将 `DifferentiableNetwork` 学到的权重直接加载到 `NonDifferentiableNetwork` 对应层（结构相同），然后在种子空间做局部搜索微调。
- 或者反过来：GA 找到的最佳种子通过 [WeightGenerator.generate_weights_from_individual](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L189) 生成权重后，作为 PPO 的 `target_network` 使用，形成闭环。

### P2：降低 GA fitness 噪声

- `evaluation_episodes` 从 5 增到 20~30，或使用固定种子评估序列。
- 对 fitness 做置信区间估计，而非仅用均值。

### P2：奖励归一化

- 对 LunarLander 原生奖励做 running mean/std 归一化（与 state normalization 类似），或至少做 reward clipping to [-10, 10]，减少大尺度 reward 对 value function 的冲击。

---

## 五、评审结论要点

| # | 根因 | 影响面 | 修复成本 | 评审建议 |
|---|------|--------|----------|----------|
| 1 | 正则化指向随机网络，MSE 压倒策略梯度 | 收敛慢、波动大、无法过 200 | 小（删/改 loss 项即可） | **必须先修**，否则任何超参调优都是浪费 |
| 2 | 零随机种子控制 | 复现差、GA 选择被噪声主导 | 小（加 seed 工具函数） | **必须先修**，否则评审无法判断改进显著性 |
| 3 | 温度退火梯度消失 + 两阶段断裂 | 训练后期崩溃、可微→不可微迁移无依据 | 中（改注意力层 + 打通流水线） | **方案重写**，建议引入 STE 并设计真正的两阶段闭环 |

**最关键一句话**：当前系统的"正则化逐渐接近不可微版本"这一核心设计意图在代码中实际被实现为"正则化拉向一个随机网络"，这是比任何超参都严重的结构性 bug，建议在评审中优先讨论并修正后再调参。
