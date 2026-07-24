# 不可微神经网络 RL 系统训练稳定性诊断报告

> 评审前置材料：梳理训练流程、奖励设计、策略更新路径、不可微环节处理方式，并定位导致"收敛慢、波动大、复现差"的三个根因。所有结论均落到具体文件 / 函数 / 数据流。

---

## 1. 系统组成与两条流水线总览

代码里实际存在**两条彼此独立、没有数据连接**的流水线：

| 流水线 | 入口 | 核心模型 | 优化方式 | 输出 |
|---|---|---|---|---|
| PPO 训练 | [training_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py) | [DifferentiableNetwork](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L252-L338) | PPO + 温度退火 + 正则化 | `policy_state_dict`、`value_state_dict` |
| 遗传算法搜索 | [genetic_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py) | [NonDifferentiableNetwork](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L182-L249) + [WeightGenerator](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L88-L279) | GA（选择 / 交叉 / 变异 / 精英） | 24 个种子（4×6） |

按照 [README.md](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/README.md#L301-L320) 的设计，GA 阶段应当"寻找最符合上步求得的不可微版本网络权重的个体"，即 GA 要消费 PPO 训练得到的目标权重。**但代码里没有任何地方把 PPO 结果喂给 GA**（证据见 §5）。

---

## 2. 训练流程与数据流

### 2.1 PPO 训练流程

入口：[TrainingService._run_training](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L85-L168)

```
gym.make(env)                              # L114，无 seed
  │
  ▼
PPOAgent(state_dim, action_dim, ...)       # ppo_agent.py L90-L179
  │  policy_net = DifferentiableNetwork    # softmax 温度近似 argmax
  │  value_net  = ValueNetwork([64,64])    # 独立 MLP critic
  │  optimizer  = Adam(policy+value)       # L163-L166
  │
  ▼
target_network = NonDifferentiableNetwork(...)   # ★随机初始化，全程不更新 (L113-L118)
agent.set_target_network(target_network)
  │
  ▼
agent.train(env, total_episodes, max_steps, update_interval=2048)
  │
  ├─ for episode: env.reset()              # L415，无 seed
  │     state = normalize_state(state)     # 在线 Welford 统计 (L181-L202)
  │     for step:
  │        action, log_prob, value = select_action(state)   # L421, 随机采样
  │        next_state, reward, done, _ = env.step(action)   # 原生奖励，无 shaping
  │        next_state = normalize_state(next_state)
  │        trajectory.append(...)          # 存归一化后的 state
  │        if total_steps % 2048 == 0:
  │           next_value = value_net(state)
  │           update(trajectory, next_value)   # ★下面详述
  │           trajectory.clear()
  │           policy_net.anneal_temperature()  # 每次 update 退火一次
  │
  ▼
返回 TrainingResult（episode_rewards / policy_losses / value_losses / temperatures）
保存到 models/ppo_{task_id}.pt
```

### 2.2 PPO 更新路径（[PPOAgent.update](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L270-L378)）

1. **GAE**（L237-L268）：`delta = r + γV(s')(1-d) - V(s)`，`λ=0.95`。
2. **优势归一化**（L295）：对整条 batch 做 `(A - μ) / (σ + 1e-8)`。
3. **PPO 裁剪**（L330-L333）：`ratio = exp(new_logp - old_logp)`，`policy_loss = -min(ratio·A, clip(ratio,1±ε)·A)`。
4. **价值损失**（L336）：`mse_loss(V, R)`（无 clip）。
5. **正则化损失**（L339-L341）：调用 [DifferentiableNetwork.get_regularization_loss](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L328-L336)，对 `policy_net` 与 `target_network` 的参数**逐元素 MSE 求和**。
6. **总损失**（L344-L349）：

   ```
   loss = policy_loss + 0.5·value_loss - 0.01·entropy + 0.1·reg_loss
   ```

7. 反传 + `clip_grad_norm_=0.5`（L352-L358），`ppo_epochs=10`，`batch_size=64`。
8. 每个 update 结束后做一次温度退火：`T ← max(T·0.995, 0.01)`（L367-L370）。

### 2.3 奖励设计

**全程使用 Gymnasium 原生奖励，无任何 shaping / 缩放 / 裁剪**。证据：grep `reward_shaping|reward_scale|reward_clip` 在 `src/` 下无命中；奖励直接来自 `env.step(action)`（[ppo_agent.py L422](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L422)、[genetic_service.py L143](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L143)），仅做累加。LunarLander-v2 的原生奖励范围约 `[-300, +300]`，并且与落地姿态、引擎点火、是否成功着陆强相关，本身方差就大。

GA 评估时（[genetic_service.py L132-L152](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L132-L152)）默认 `evaluation_episodes=5`，对 argmax 确定性策略取均值作为 fitness。

### 2.4 不可微环节的处理方式

不可微点有两处：

| 位置 | 不可微操作 | 代码 | 近似方式 |
|---|---|---|---|
| 注意力选择 | `idx = argmax(q1@k1.T)` | [network.py L97](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L97) | `weights = softmax(attention / T)`，`r = weights @ v`（[network.py L162-L168](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L162-L168)） |
| 动作选择 | `action = argmax(logits)`（评估/GA） | [genetic_service.py L141](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L141) | PPO 训练时用 `Categorical(probs).sample()`（[ppo_agent.py L226-L231](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L226-L231)）保留探索；评估/GA 用确定性 argmax |
| GA 权重映射 | LCG 整数 → 浮点 → 最大值归一化 | [genetic_algorithm.py L115-L187](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L115-L187) | 不可微，完全由 GA 黑盒搜索，无梯度路径 |

"逐渐接近不可微版本"依赖两件事：
1. 温度退火 `1.0 → 0.01`；
2. 正则化项把可微网络参数拉向 `target_network`。

这两件事的实现都有严重问题，见 §5。

---

## 3. GA 流水线与数据流

入口：[GeneticService._run_search](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L84-L199)

```
gym.make(env)                                          # L94，无 seed
  │
  ▼
network = NonDifferentiableNetwork(state_dim, action_dim)    # ★全新随机网络，与 PPO 无关
network_shapes = {name: param.shape for ...}
  │
  ▼
evaluate_individual(ind):
    weights = weight_generator.generate_weights_from_individual(ind, network_shapes)
        # 对每个 layer_name:
        #   accumulated = Σ weight_coef · (LCG(seed,a,b,count) → [-1,1] 归一化)
        #   accumulated /= Σ weight_coef
        #   seed=0 的位置跳过
    weight_generator.apply_weights_to_network(network, weights)
    for ep in range(evaluation_episodes):     # 默认 5
        state = env.reset()                   # ★无 seed；★不做状态归一化
        episode_reward += 原生 reward
        action = logits.argmax()              # argmax 确定性，无探索噪声
    return mean_reward
  │
  ▼
ga.run(evaluate_fn, max_generations=100, target_fitness=200)
  # initialize_population → evaluate_population → evolve (精英+变异+交叉+遍历)
```

关键观察：
- 评估时**不做状态归一化**（对比 PPO 训练里 [normalize_state](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L181-L202)），所以同一份权重在 PPO 归一化分布和 GA 原始分布下表现会不一致。
- 评估**用 argmax 确定性策略**，没有 ε-greedy / 采样；这意味着权重的 fitness 完全由环境初始状态和确定性轨迹决定，高方差。
- `evaluation_episodes=5` 对 LunarLander 这种奖励方差大的环境远远不够（5 个随机初始状态的均值误差极大）。

---

## 4. 代码层面发现的关键事实（用于支撑根因）

1. **`target_network` 是一次性随机初始化的 `NonDifferentiableNetwork`，训练全程不更新**：[training_service.py L113-L118](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L113-L118)；[PPOAgent.set_target_network](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L380-L385) 把 `requires_grad=False` 后再无写入。[DifferentiableNetwork.copy_weights_from](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L324-L326) 已定义但**全工程无调用点**（grep 只命中定义行）。
2. **正则化是参数级 MSE，不是功能级 / 输出级匹配**：[network.py L328-L336](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L328-L336) 仅对 `param1` 和 `param2` 做 `F.mse_loss`。这与"可微前向行为逼近不可微前向行为"不是一回事——尤其当一个用 softmax、一个用 argmax 时，相同参数下前向行为完全不同。
3. **没有任何全局种子**：grep `manual_seed|np.random.seed|random.seed|env.reset(seed` 在 `src/` 下零命中。涉及 RNG 的位置：
   - [PPOAgent.update L308](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L308)：`np.random.shuffle(indices)`
   - [Individual.create_random L50](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L47-L51)：`np.random.randint(...)`
   - [GeneticAlgorithm.mutate L381-L387](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L381-L387)：`random.randint`
   - [GeneticAlgorithm.crossover L407-L408](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L407-L408)：`random.sample`
   - `gym.make` 后 `env.reset()` 均不传 seed：[ppo_agent.py L415](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L415)、[genetic_service.py L134](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L134)、[evaluation_service.py L73](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/evaluation_service.py#L73)
   - 网络参数初始化使用 PyTorch 默认，无 `torch.manual_seed`。
4. **PPO 与 GA 完全解耦**：[GeneticService._run_search](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L84-L199) 里 `network = NonDifferentiableNetwork(...)` 直接 new 一个随机网络；GA 没有入参接收 PPO 权重，也没有调用 `PPOAgent.save/load` 或 `copy_weights_from`。请求模型 [GeneticStartRequest](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/schemas/requests.py#L22-L40) 没有任何字段能传 PPO 结果路径或权重。
5. **温度退火与梯度消失**：可微注意力层在 [network.py L162](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L162) 做 `softmax(attention / T)`。当 `T → 0.01` 时，softmax 退化为近似 one-hot，雅可比 `∂y/∂x = (1/T) y(δ−y)` 中 `y_max(1−y_max)` 以 `exp(−Δ/T)` 量级消失，1/T 因子无法抵消，梯度数值上归零。两层注意力叠加后，对 `linear_q1/k1/q2/k2` 的梯度几乎为 0。
6. **退火是按 update 次数衰减、与学习进度无关**：[ppo_agent.py L367-L370](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L367-L370)，没有基于 loss / reward / 梯度范数的反馈控制。`update_interval=2048` 步、episode 长短差异（坠毁 100 步 vs 成功 1000 步）都会让每个 episode 触发的退火次数不一致。
7. **GA fitness 高方差 + 不归一化状态 + 确定性 argmax**：见 §3。

---

## 5. 三个根因（按对"收敛慢 / 波动大 / 复现差"的影响排序）

### 根因 #1：正则化把可微策略持续拉向一个**随机且永不更新**的不可微网络

**症状映射**：收敛慢 + 波动大。

**证据链**：

1. [training_service.py L113-L118](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L113-L118) 在训练开始时 `NonDifferentiableNetwork(state_dim, action_dim)` 用 PyTorch 默认初始化得到一个随机网络 `target_network`，立即 `agent.set_target_network(target_network)`。
2. [ppo_agent.py L380-L385](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L380-L385) 将其 `eval()` 并 `requires_grad=False`，此后再无写入。
3. 每次 PPO 更新（共 `ppo_epochs × (buffer_size/batch_size)` 次）都计算 `reg_loss = Σ MSE(policy_params, target_params.detach())`（[network.py L328-L336](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L328-L336)），并以 `regularization_coef=0.1` 加入总损失（[ppo_agent.py L344-L349](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L344-L349)）。

**为什么这是 bug**：

- 设计意图（[README L301](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/README.md#L301)）是"用正则化逐渐接近不可微版本"。但"不可微版本"应是"当前可微策略在 T→0 极限下对应的 argmax 网络"或"一个行为等价的不可微网络"，而**不是一个与训练无关的随机网络**。
- 结果：每步反传里有 ~10% 的梯度向量指向一个固定随机点 `θ_rand`，与 PPO 的策略梯度方向（提升 reward）做无意义的竞争。这会：
  - 拉慢收敛（一部分梯度被浪费在回归随机点上）；
  - 引入不随训练衰减的固定扰动，表现为 reward 曲线长期抖动；
  - 当温度变低、可微网络梯度本身变弱（根因 #3）时，这 10% 的随机梯度会**相对放大**，直接把策略拖离已学到的解。
- 进一步的语义错误：即使要做"权重对齐"，对两个结构相同但算子不同（softmax vs argmax）的网络做参数 MSE，也不能保证前向行为接近——因为 argmax 对参数是分段常数的，参数上的小幅对齐在前向上意义有限。正确做法是对同一批 state 计算 soft 输出与 hard(argmax) 输出的 KL / MSE（功能级正则），或用 straight-through / Gumbel-Softmax。

**数据流示意**：

```
随机初始化 θ_target (固定)
        │
        ▼ reg_loss = MSE(θ_policy, θ_target)
θ_policy ←──── 0.1·∇reg_loss (随机方向，恒定)
θ_policy ←──── PPO 策略梯度 (奖励方向)
        └─ 两个方向冲突 → 有效步长被削弱 + 扰动恒定 → 慢收敛 + 抖动
```

---

### 根因 #2：全链路零种子控制——环境、PyTorch、NumPy、Python random 全部非确定

**症状映射**：复现差（直接）+ 波动大（间接）。

**证据链**：全 `src/` 目录 grep `manual_seed|np.random.seed|random.seed|env.reset(seed` 零命中（仅 `tests/` 里有硬编码 seed，那是测试用，不影响训练）。受影响的 RNG 调用点见 §4 第 3 条。

**具体后果**：

- **PPO 侧**：同样的超参两次运行，网络初始权重不同、`env.reset()` 初始状态不同、GAE 前的 shuffle 不同——三个方差源叠加，reward 曲线无法对齐。
- **GA 侧**：初始种群完全随机（[Individual.create_random L50](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L47-L51)）；评估时 `env.reset()` 无 seed，同一个体在不同代评估时 fitness 都会漂（因为 `individual.fitness == -inf` 才重评，[genetic_algorithm.py L545-L547](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L545-L547)，但精英从 archive 回来的个体保留的是历史 fitness，在新随机环境下不一定复现）。
- **PPO 评估侧**：[PPOAgent.evaluate L505](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L505) 调 `env.reset()` 也不传 seed，所以"200 分及格线"在不同 run 下不具可比性。
- **NumPy / Python random 混用**：GA 里 `np.random`（种群初始化）和 `random.random()`（变异/交叉/精英回归，[genetic_algorithm.py L377-L408](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L377-L408)）是两个独立 RNG 流，即便未来只设一个 seed 也无法同时确定两者。

**评审建议**：训练入口（[training_service._run_training](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L85) 和 [genetic_service._run_search](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L84)）需要接收一个 `seed` 字段，并在最开头依次调 `torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); env.reset(seed=seed)`；评估时用固定 seed 列表取均值，否则 fitness 不可比较。

---

### 根因 #3：温度退火策略导致 softmax 注意力梯度消失，且 PPO → GA 两阶段断裂

**症状映射**：收敛慢（后半程停学）+ 波动大（硬切换式坍塌）+ 复现差（坍塌时机随机）。

**证据链与机制**：

1. **温度衰减与梯度饱和**：
   - 退火发生在每次 `update()` 末尾（[ppo_agent.py L367-L370](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L367-L370)），`T_k = 1.0 · 0.995^k`，下限 0.01。
   - 可微注意力 [network.py L162-L168](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L162-L168) 里 `weights = softmax(attention/T)`，`r = weights @ v`。
   - 网络里有**两层**这样的 attention（[DifferentiableNetwork L278-L291](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L278-L291)），梯度要经过两次 softmax 雅可比。T 低时雅可比谱半径以 `exp(−Δ/T)` 趋于 0，两层叠加后 `layer1.linear_q1/k1/q2/k2` 的梯度先死。
   - 现象：训练前中期 reward 上升，T 降到约 0.1 以下后，策略参数突然"冻住"——这表现为 reward 曲线在某点后停止改进甚至回落（因为 logits 仍会被 critic/entropy 项小幅扰动但注意力不再有效组织）。这是典型的"低温硬注意力梯度消失"。
   - 更严重的是退火**没有任何反馈控制**：不知道当前梯度是否已经够小就继续降 T。
2. **PPO → GA 断裂**：
   - 设计要求 GA 搜索"最符合上步求得的不可微版本网络权重的个体"（[README L320](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/README.md#L320)）。但：
     - [GeneticService._run_search L112](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L112) 直接 `NonDifferentiableNetwork(...)` 新建一个随机网络用来"获取 network_shapes"；
     - [WeightGenerator.generate_weights_from_individual](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L189-L253) 只产出 LCG 权重，GA 的适应度是 `env` 累计奖励（[genetic_service.py L119-L152](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L119-L152)），而**不是"LCG 生成权重与 PPO 不可微版本权重的距离"**；
     - 请求模型 [GeneticStartRequest](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/schemas/requests.py#L22-L40) 没有 PPO 模型路径字段，没有 `previous_training_task_id`，无法接入第一阶段产物。
   - 后果：GA 实际在一个随机权重空间里盲搜 24 个种子到 [-1,1] 权重的 LCG 映射，期望在 LunarLander 上 ≥200。LCG → normalize → 加权融合后权重分布与可训练 PPO 权重分布完全不同，GA 等于是在另一个（更难的）优化问题上从零开始；这就是"PPO 训出来的策略对 GA 没有任何帮助，GA 收敛极慢、偶有幸运个体出现 → 波动巨大"的根因。
3. **评估分布不一致**（放大波动）：
   - PPO 训练用状态归一化（[ppo_agent.py L181-L202](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L181-L202)），动作是 `Categorical.sample()`（L231）；
   - GA 评估不过归一化、动作是 `argmax`（[genetic_service.py L137-L142](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L137-L142)）；
   - 两者看到的 state 分布与策略随机性不同，PPO 阶段的"好权重"在 GA 评估下未必好，进一步加大两阶段之间的 gap。

**数据流断裂示意**：

```
PPO 训练 ──save──> models/ppo_{id}.pt   (policy_net + value_net + state_mean/std)
                            │
                            │  ✗ 没有任何代码读这个文件喂给 GA
                            ▼
GA 搜索 ──new──> NonDifferentiableNetwork(随机初始化)
                 LCG 权重 → 网络 → argmax 动作 → env reward
                 fitness = mean(5 个未种子化的 env.reset 的累积奖励)
```

---

## 6. 其他次要问题（评审可一并讨论，但不是三大根因）

- **价值损失无 clip**（[ppo_agent.py L336](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L336)）：标准 PPO 推荐 clipped value loss，否则 critic 在大 TD 误差下会抖。
- **GA 变异把 `a` 和 `b`（LCG 参数）也当种子随机改**（[genetic_algorithm.py L382-L383](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L382-L383)）：`col∈[0,5]` 全覆盖，改 `a,b` 会让同一行所有种子生成的 LCG 序列完全改变（因为 LCG 递推依赖 a,b），属于高破坏性变异，容易把已积累的好结构打散，解释 GA 曲线的大回退。
- **精英档案回归概率**（[genetic_algorithm.py L456-L481](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L456-L481)）每次 `evolve` 只返回"第一个"命中概率的精英，与文档"适应度越大概率越高"不完全一致，且 archive 内个体可能陈旧。
- **`layer2_proj` 是超出 prompt 规格的额外线性层**（[network.py L225](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L225)、[L293](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L293)）：对 LunarLander 从 72→6 是必要的，但 prompt 原本写的是"第二层输出 6 维"，评审需要确认是否允许这个额外投影，否则不可微网络的结构与 prompt 声明不一致。
- **`save/load` 没有保存温度和优化器 epoch 计数**（[ppo_agent.py L528-L537](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L528-L537)）：resume 训练会从 T=1.0 重新退火，策略会被重新扰动。

---

## 7. 修复优先级（给评审会的直接建议）

| 优先级 | 动作 | 对应根因 | 涉及文件 |
|---|---|---|---|
| P0 | 训练入口统一 seed（torch / numpy / random / env.reset(seed=)），并写入请求模型 | #2 | [requests.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/schemas/requests.py)、[training_service.py L85](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L85)、[genetic_service.py L84](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L84) |
| P0 | 移除或改写正则化：(a) 短期先把 `regularization_coef` 置 0 验证基线；(b) 正确实现为功能级（对同一 batch state 计算 `KL(soft_policy ‖ hard_policy)`）或用 straight-through；(c) 若坚持 weight 对齐，至少让 target 用当前 policy 的 hard 版本并周期更新 | #1 | [network.py L328-L336](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L328-L336)、[ppo_agent.py L339-L349](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L339-L349)、[training_service.py L113-L118](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/training_service.py#L113-L118) |
| P0 | 把 PPO 训练结果接入 GA：`GeneticStartRequest` 增加 `policy_model_path`，GA fitness 改为"LCG 权重与 PPO 不可微版本权重的距离"（或至少用 PPO 学到的 weights 作为 GA 初始精英）；同时评估时统一状态归一化（使用 PPO 保存的 `state_mean/std`）与固定 seed 列表 | #3 | [requests.py L22-L40](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/schemas/requests.py#L22-L40)、[genetic_service.py L112-L152](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L112-L152)、[genetic_algorithm.py L189-L253](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L189-L253) |
| P1 | 温度退火不要固定 schedule：改为基于注意力熵或梯度范数的自适应；或直接换成 Gumbel-Softmax / Straight-Through；保留一个较高的最小 T（如 0.1）并加 entropy 下限 | #3 | [network.py L162](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L162)、[ppo_agent.py L367-L370](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L367-L370) |
| P1 | GA 评估增加 `evaluation_episodes`（≥20），评估 env 用固定 seed 列表；变异时保护 `a,b` 两列或对其用更小变异率 | #2/#3 | [genetic_service.py L133](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/services/genetic_service.py#L133)、[genetic_algorithm.py L381-L387](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/genetic_algorithm.py#L381-L387) |
| P2 | 加 value clipping、保存温度到 checkpoint、确认 `layer2_proj` 是否合规 | 次要 | [ppo_agent.py L336](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L336)、[L528-L537](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/ppo_agent.py#L528-L537)、[network.py L225](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Squirtle/backend/src/models/network.py#L225) |

---

## 8. 一句话结论

当前的不稳定**不是超参问题**，而是三处结构性缺陷叠加：(1) 正则化目标是一个随机、永不更新的不可微网络，持续给策略梯度注入固定噪声；(2) 全链路没有任何随机种子，reward / fitness 数字在 run 之间、代之间都不可比；(3) 低温 softmax 注意力梯度消失让后半程停学，且 PPO 训练产物根本没有传给 GA，GA 在另一个分布上盲搜。建议评审时按 §7 的 P0 项先修，再谈调参。
