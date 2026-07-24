# 不可微神经网络强化学习系统 — 训练不稳定根因分析报告

> 评审用途：算法组方案评审前置分析  
> 分析范围：PPO训练流程、奖励设计、策略更新路径、不可微环节处理  
> 环境：LunarLander-v2, PyTorch, Gymnasium

---

## 一、现有系统训练流程梳理

### 1.1 整体架构数据流

```
┌─────────────────────────────────────────────────────────────────────┐
│                        两个独立优化流程                                │
├─────────────────────────────────┬───────────────────────────────────┤
│        PPO训练流程               │        遗传算法搜索流程              │
├─────────────────────────────────┼───────────────────────────────────┤
│ 1. 创建Gym环境                   │ 1. 创建Gym环境                     │
│ 2. 随机初始化DifferentiableNetwork│ 2. 随机初始化种群(50个个体)          │
│ 3. 创建随机NonDifferentiableNetwork│ 3. 每个个体: 24个种子 → LCG生成权重  │
│    作为target_network(永不更新)   │ 4. 权重注入NonDifferentiableNetwork │
│ 4. for episode in 1..1000:       │ 5. 在环境中运行argmax策略             │
│    a. 环境reset                  │ 6. 累计reward作为fitness            │
│    b. 每步: select_action →      │ 7. 锦标赛选择 → 交叉/变异 → 精英保留  │
│       存储轨迹(states/acts/rews) │ 8. 每代插入遍历个体                  │
│    c. 每2048步: PPO更新          │ 9. 重复至max_generations            │
│       - GAE计算advantage         │                                   │
│       - 10个epoch SGD            │ 注: 与PPO流程无任何数据交互          │
│       - reg_loss → 随机target    │                                   │
│       - 温度退火 *0.995          │                                   │
│ 5. 直到avg_last_100 ≥ 200        │                                   │
└─────────────────────────────────┴───────────────────────────────────┘
```

### 1.2 奖励设计

奖励直接来自Gymnasium LunarLander-v2环境，无任何reward shaping：
- 着陆垫中心：+100~+140分
- 坠毁：-100分
- 每条腿着陆：+10分
- 每步主引擎点火：-0.3分
- 每步侧引擎点火：-0.03分

代码位置：环境奖励由Gymnasium内部计算，训练循环中直接使用原始reward（[ppo_agent.py#L422](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L422)），无缩放、裁剪、塑形。

### 1.3 策略更新路径（PPO）

**关键超参数**（[config.py#L27-L35](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/config.py#L27-L35)）：

| 参数 | 值 | 说明 |
|------|-----|------|
| learning_rate | 3e-4 | Adam |
| gamma | 0.99 | 折扣因子 |
| gae_lambda | 0.95 | GAE |
| epsilon | 0.2 | PPO裁剪 |
| ppo_epochs | 10 | 每批更新轮次 |
| batch_size | 64 | 小批量大小 |
| update_interval | 2048 | 每N步更新一次 |
| value_coef | 0.5 | 价值损失系数 |
| entropy_coef | 0.01 | 熵奖励系数 |
| max_grad_norm | 0.5 | 梯度裁剪 |

**更新路径**（[ppo_agent.py#L270-L378](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L270-L378)）：

```
收集轨迹 (update_interval=2048步)
    │
    ├─ states: 归一化后的状态（归一化统计量在收集过程中持续变化！）
    ├─ actions: Categorical采样
    ├─ old_log_probs: 收集时的log概率
    ├─ rewards: 原始环境奖励
    ├─ values: value_net估计
    └─ dones: 终止标志
    │
    ▼
计算GAE (compute_gae)
    │  delta = r + γV(s')(1-d) - V(s)
    │  gae = δ + γλ(1-d)gae
    │  advantages = gae序列
    │  returns = advantages + values
    │
    ▼
advantage归一化: (A - mean(A)) / (std(A) + 1e-8)
    │
    ▼
for epoch in 1..10:
    shuffle indices
    for batch in mini-batches(64):
        ├─ logits = policy_net(batch_states)      ← 可微网络（带temperature）
        ├─ values = value_net(batch_states)
        ├─ new_log_probs = Categorical(softmax(logits)).log_prob(actions)
        ├─ ratio = exp(new_log_probs - old_log_probs)
        ├─ surr1 = ratio * advantages
        ├─ surr2 = clip(ratio, 1-ε, 1+ε) * advantages
        ├─ policy_loss = -min(surr1, surr2).mean()
        ├─ value_loss = MSE(values, returns)
        ├─ entropy = Categorical熵.mean()
        ├─ reg_loss = MSE(policy_net.params || target_net.params)  ← ⚠️ target是随机的
        │
        ├─ total_loss = policy_loss + 0.5*value_loss - 0.01*entropy + 0.1*reg_loss
        │
        └─ backprop → grad_clip(0.5) → Adam.step()
    │
    ▼
温度退火: temperature *= 0.995, floor at 0.01
```

### 1.4 不可微环节及其处理方式

系统涉及两处不可微操作，处理方式如下：

| 不可微操作 | 位置 | 可微近似方式 | 代码位置 |
|-----------|------|-------------|---------|
| `argmax(attention)` | 注意力层索引选择 | softmax(attention / temperature) + 温度退火 | [network.py#L162](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/network.py#L162) |
| 硬索引选择 `v[idx]` | gather操作 | 软加权 `weights @ v`（bmm） | [network.py#L168](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/network.py#L168) |

**不可微→可微的具体实现**：

```python
# 不可微版本 (NonDifferentiableAttentionLayer.forward)
idx = attention.argmax(dim=-1)               # 不可微
r = torch.gather(v, 1, idx_expanded)         # 硬选择

# 可微版本 (DifferentiableAttentionLayer.forward)
weights = F.softmax(attention / temperature, dim=-1)  # 可微
r = torch.bmm(weights, v)                    # 软选择
```

**正则化约束**（[network.py#L328-L337](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/network.py#L328-L337)）：通过MSE损失让策略网络权重逼近目标网络权重，系数0.1。

---

## 二、导致训练不稳定的三个根因

### 根因一（致命）：正则化目标网络随机初始化且永不更新，正则化梯度方向完全错误

**严重程度：🔴 致命 — 直接导致收敛失败和持续波动**

#### 问题描述

训练流程中，用于正则化的"不可微目标网络"在训练开始时随机初始化一次，之后从未被更新。正则化损失持续推动策略网络去逼近这个随机网络，与PPO策略梯度方向形成直接冲突。

#### 证据链

**证据1：目标网络创建时随机初始化**
- 文件：[training_service.py#L113-L118](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/services/training_service.py#L113-L118)
```python
# 创建目标网络（不可微版本）用于正则化
target_network = NonDifferentiableNetwork(
    state_dim=state_dim,
    action_dim=action_dim
)                    # ← 此处调用nn.Linear的默认初始化(kaiming均匀)
agent.set_target_network(target_network)  # ← 只调用一次，之后不再更新
```

**证据2：set_target_network只设置一次，无后续更新机制**
- 文件：[ppo_agent.py#L168-L169](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L168-L169)
```python
# 目标网络（不可微版本，用于正则化）
self.target_network: Optional[nn.Module] = None  # 永远只是初始随机网络
```
- 文件：[ppo_agent.py#L380-L385](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L380-L385)
```python
def set_target_network(self, target_network: nn.Module) -> None:
    self.target_network = target_network.to(self.device)
    self.target_network.eval()
    for param in self.target_network.parameters():
        param.requires_grad = False
    # 没有任何类似 soft_update / hard_update / sync_from_policy 的方法
```

**证据3：每个PPO batch都计算指向随机网络的正则化梯度**
- 文件：[ppo_agent.py#L338-L348](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L338-L348)
```python
# 正则化损失（逼近目标网络）
reg_loss = torch.tensor(0.0).to(self.device)
if self.target_network is not None:
    reg_loss = self.policy_net.get_regularization_loss(self.target_network)

# 总损失
loss = (
    policy_loss 
    + self.value_coef * value_loss 
    - self.entropy_coef * entropy
    + self.regularization_coef * reg_loss  # ← coef=0.1，每步都拉向随机权重
)
```

**证据4：get_regularization_loss是逐参数MSE**
- 文件：[network.py#L328-L337](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/network.py#L328-L337)
```python
def get_regularization_loss(self, target_network: nn.Module) -> torch.Tensor:
    loss = torch.tensor(0.0, device=next(self.parameters()).device)
    for (name1, param1), (name2, param2) in zip(
        self.named_parameters(),
        target_network.named_parameters()
    ):
        loss += F.mse_loss(param1, param2.detach())  # ← param2是随机的且固定不变
    return loss
```

#### 数据流影响

```
随机初始化 target_network (θ_random, 固定)
         │
         ▼ reg_loss = 0.1 * MSE(θ_policy || θ_random)
         │
    PPO总损失 = policy_gradient_loss + value_loss - entropy + reg_loss
         │
         ▼
    反向传播时存在两个互相冲突的梯度信号：
    ① policy gradient: 朝着高回报方向更新 θ_policy
    ② reg gradient:   朝着随机权重 θ_random 方向更新 θ_policy
         │
         ▼
    结果：θ_policy在两个方向间震荡，无法稳定收敛
         即使policy gradient方向正确，0.1系数的随机方向拉力
         在每个epoch×每个batch上持续注入噪声
```

#### 对症状的解释

| 症状 | 解释 |
|------|------|
| 收敛慢 | 每步更新都有0.1系数的梯度把参数拉向随机点，等效于在损失曲面中添加了一个持续的随机引力源 |
| 波动大 | 两个目标（max reward vs match random weights）本质冲突，训练过程表现为震荡 |
| 复现差 | 随机target每次运行都不同（无全局种子），每次的"引力方向"都不一样 |

---

### 根因二（严重）：状态归一化统计量在线更新导致训练数据分布不一致

**严重程度：🟠 严重 — 导致价值估计偏差和策略梯度有偏**

#### 问题描述

状态归一化的running mean/std在每一步环境交互中都被更新，但轨迹中存储的是**已经归一化后的状态值**。这意味着同一批训练数据中，早期样本和晚期样本使用了不同的归一化基准，违反了训练数据i.i.d假设。

#### 证据链

**证据1：normalize_state每步都更新统计量**
- 文件：[ppo_agent.py#L181-L202](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L181-L202)
```python
def normalize_state(self, state: np.ndarray, update_stats: bool = True) -> np.ndarray:
    if update_stats:
        self.state_count += 1
        delta = state - self.state_mean
        self.state_mean += delta / self.state_count           # ← 每步更新
        self.state_std = np.sqrt(
            ((self.state_count - 1) * self.state_std ** 2 + delta * (state - self.state_mean)) 
            / self.state_count
        )
        self.state_std = np.maximum(self.state_std, 1e-6)
    return (state - self.state_mean) / self.state_std         # ← 立即用新统计量归一化
```

**证据2：训练循环中每步交互后立即归一化并存入轨迹**
- 文件：[ppo_agent.py#L414-L432](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L414-L432)
```python
for episode in range(total_episodes):
    state, _ = env.reset()
    state = self.normalize_state(state)           # ← 用当前mean/std归一化，更新统计量
    
    for step in range(max_steps):
        action, log_prob, value = self.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        next_state = self.normalize_state(next_state)  # ← mean/std已变，再归一化
        
        trajectory.states.append(state)               # ← 存储的是旧统计量下归一化的值
        trajectory.rewards.append(reward)
        trajectory.values.append(value)               # ← value是用旧mean/std的state计算的
        
        state = next_state
```

**证据3：update_interval=2048步期间统计量持续漂移**
- 文件：[ppo_agent.py#L387-L392](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L387-L392)
```python
def train(
    self,
    env,
    total_episodes: int = 1000,
    max_steps: int = 1000,
    update_interval: int = 2048,    # ← 每2048步更新一次
    ...
)
```

在2048步的收集窗口内（约5-10个LunarLander episode），state_mean和state_std持续变化，但所有已收集的states都是用收集当时的统计量归一化的"快照"。

**证据4：PPO更新时用存储的已归一化states进行前向传播**
- 文件：[ppo_agent.py#L282-L322](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L282-L322)
```python
def update(self, trajectory: Trajectory, next_value: float) -> Dict[str, float]:
    states = torch.FloatTensor(np.array(trajectory.states)).to(self.device)
    # ↑ 这些states是用2048步收集期间不同时间点的mean/std归一化的
    
    # ... 10个epoch的训练中 ...
    for start in range(0, dataset_size, self.batch_size):
        batch_states = states[batch_indices]
        logits = self.policy_net(batch_states)   # ← 网络看到的是混合分布的输入
        values = self.value_net(batch_states)
```

#### 数据流影响

```
时间线 (2048步收集窗口):
t=0:    mean_0, std_0  → normalize(s_0)  → 存入trajectory
t=1:    mean_1, std_1  → normalize(s_1)  → 存入trajectory
t=2:    mean_2, std_2  → normalize(s_2)  → 存入trajectory
...
t=2047: mean_2047, std_2047 → normalize(s_2047) → 存入trajectory

PPO更新时：
value_net和policy_net对 batch_states = [s_0', s_1', ..., s_2047']
  其中 s_t' = (raw_s_t - mean_t) / std_t  ← 每个样本用了不同的归一化参数

问题：
① 同一输入维度在不同样本上处于不同尺度 → value_net难以拟合
② GAE中的V(s_t)是用mean_t计算的，但V(s_{t+1})是用mean_{t+1}计算的
   → TD target中的value尺度不一致 → advantage估计有偏
③ PPO的ratio = exp(new_logp - old_logp)，old_logp在收集时用的是
   旧归一化下的分布，new_logp在更新时用的是当前网络（但输入是旧归一化数据），
   两者分布基准不一致 → ratio估计不准 → 裁剪逻辑失效
```

#### 量化影响

- LunarLander-v2状态维度为8，初始探索阶段（前100 episodes）state_mean/std变化剧烈
- 2048步窗口足够让running统计量发生显著变化（特别是着陆成功后状态分布突变）
- 价值网络接收非i.i.d输入，MSE损失无法收敛到正确值，value_loss持续偏高
- 观察代码中result.value_losses无任何平滑机制，波动会直接反映到策略梯度中

---

### 根因三（严重）：PPO训练与遗传算法搜索完全脱节，GA适应度函数偏离题目目标，且无全局随机种子控制

**严重程度：🟠 严重 — 导致两阶段优化失效、复现性差**

#### 问题描述

题目要求的流程是：① PPO训练可微网络→② 用GA寻找匹配该网络权重的不可微种子。但代码中PPO和GA是两个完全独立的线程任务，没有任何数据传递；GA的适应度函数是环境reward而非权重匹配度；全代码库无任何随机种子设置。

#### 证据链

**证据1：PPO训练完成后模型只保存到本地文件，GA模块完全无法访问**
- 文件：[training_service.py#L145-L149](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/services/training_service.py#L145-L149)
```python
# 保存模型
model_path = f"models/ppo_{task.task_id}.pt"
import os
os.makedirs("models", exist_ok=True)
agent.save(model_path)
# GA流程没有任何地方读取这个模型文件
```

**证据2：GA的适应度函数是环境累计reward，而非权重匹配度**
- 文件：[genetic_service.py#L119-L152](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/services/genetic_service.py#L119-L152)
```python
def evaluate_individual(individual: Individual) -> float:
    # 生成权重
    weights = weight_generator.generate_weights_from_individual(individual, network_shapes)
    weight_generator.apply_weights_to_network(network, weights)
    
    # 评估多个回合取平均 —— fitness是环境reward，不是与PPO网络的权重匹配度！
    total_reward = 0.0
    for _ in range(task.config.evaluation_episodes):
        state, _ = env.reset()
        episode_reward = 0.0
        while True:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state)  # ← 未做状态归一化！
                logits = network(state_tensor)
                action = logits.argmax().item()
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            state = next_state
            if terminated or truncated:
                break
        total_reward += episode_reward
    return total_reward / task.config.evaluation_episodes
```

题目原文："用遗传算法寻找最符合上步求得的不可微版本网络权重的个体"——适应度应为不可微网络权重与PPO训练网络权重的负MSE，但代码中完全相反，是在做独立的RL。

**证据3：GA评估时未做状态归一化，与PPO训练分布不匹配**
- 文件：[genetic_service.py#L139](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/services/genetic_service.py#L139)
```python
state_tensor = torch.FloatTensor(state)  # 原始state，未归一化
```
而PPO训练时（[ppo_agent.py#L416](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L416)）：
```python
state = self.normalize_state(state)  # 归一化后才输入网络
```
即使GA找到了高reward权重，它学到的是raw state的映射，而PPO网络学的是normalized state的映射，两者不可迁移。

**证据4：整个代码库没有设置任何全局随机种子**

对代码库的完整搜索确认：
- 无 `torch.manual_seed()`
- 无 `np.random.seed()`
- 无 `random.seed()`
- 无 `env.reset(seed=...)`

涉及随机数的地方：
- [genetic_algorithm.py#L50](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/genetic_algorithm.py#L50): `np.random.randint()` 初始化种群
- [genetic_algorithm.py#L381-L387](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/genetic_algorithm.py#L381-L387): `random.randint()` 变异
- [genetic_algorithm.py#L407-L408](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/genetic_algorithm.py#L407-L408): `random.sample()` 交叉
- [ppo_agent.py#L308](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/ppo_agent.py#L308): `np.random.shuffle()` batch打乱
- PPO中Categorical采样：依赖PyTorch全局种子
- 环境初始化：`gym.make()` 无seed参数

**证据5：两个服务独立初始化，无协同机制**
- [training_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/services/training_service.py) 和 [genetic_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/services/genetic_service.py) 各自持有独立的线程池、独立的环境实例、独立的网络实例，没有任何方法把PPO的训练结果（policy_net权重、state_mean/std）传递给GA模块。

#### 数据流影响

```
题目预期流程:
PPO训练可微网络(θ_diff) → θ_diff收敛且温度接近0 → 固定θ_diff
    → GA搜索: fitness = -MSE(θ_non_diff(seed), θ_diff) → 最优种子

代码实际流程:
PPO训练: 可微网络被正则化拉向随机θ_target，θ_diff学不好
    ↓ (无数据传递)
GA搜索: 独立在环境中做黑盒优化，fitness=env_reward
    GA的网络用raw state，PPO用normalized state → 不可迁移
    每代都插入traversal个体(其他种子全为0) → 引入严重噪声
    变异50%概率随机交换相邻行 → 破坏种子的行权重结构
```

#### 对症状的解释

| 症状 | 解释 |
|------|------|
| 收敛慢 | 两阶段优化变成两个独立的低效优化，PPO受根因一干扰，GA在巨大的种子空间(24维int)做黑盒搜索 |
| 波动大 | GA每代插入traversal个体（除[0,0]外全0），其LCG a=b=0（[genetic_algorithm.py#L129-L130](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/genetic_algorithm.py#L129-L130)），生成的权重全0，直接拉低种群平均适应度 |
| 复现差 | 7个随机源（torch/numpy/random/gym/env初始化/种群初始化/PPO采样/GA操作）无任何种子控制，每次运行结果完全不同 |

---

## 三、根因优先级总结

| 优先级 | 根因 | 影响范围 | 修复难度 | 预期效果 |
|--------|------|---------|---------|---------|
| P0 | 正则化target随机且永不更新 | 策略更新方向 | 低 — 改为从策略网络定期hard copy到target网络，或在温度退火后再做正则化，或去掉reg_loss直到温度降到阈值以下 | 消除最大噪声源，训练曲线应立即平滑 |
| P1 | 状态归一化在线漂移 | 价值估计 + 策略梯度 | 中 — 收集阶段只记录raw state，更新时用冻结的统计量（收集窗口开始时的mean/std）做归一化，或归一化只在episode边界更新 | 价值损失收敛，advantage估计准确 |
| P2 | PPO-GA脱节 + 无随机种子 | 两阶段协同 + 复现性 | 中高 — 增加pipeline：PPO完成后将policy_net权重和归一化参数传给GA，GA fitness改为权重匹配MSE；全局设置torch/numpy/random/env种子 | 复现性保障，GA搜索目标正确 |

---

## 四、附加发现（非主要根因但值得注意）

1. **不可微网络第二层维度与Prompt描述不一致**：[network.py#L225](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/network.py#L225) 使用 `layer2_proj = nn.Linear(hidden_dim * 3, 6)` 做投影，但Prompt描述第二层"结构与第一层相同，输入为18维，输出为6维"，注意力层输出的是input_dim*3=72维，加了一个额外线性层，这改变了网络容量。

2. **traversal个体的LCG参数为0**：[genetic_algorithm.py#L67-L68](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/genetic_algorithm.py#L67-L68) 创建traversal个体时只有seeds[0,0]非零，其余包括a和b列都为0。而lcg_random在a==0且b==0时返回全0（[genetic_algorithm.py#L129-L130](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/models/genetic_algorithm.py#L129-L130)），导致traversal个体几乎不生成任何有效权重，每代都在种群中注入一个"废"个体。

3. **温度退火频率**：温度在每次PPO update后衰减（每2048步），而非每episode衰减。1000 episodes约有100-200次更新，温度从1.0降到0.37-0.13，可能在训练结束时温度仍不够低，软选择和硬选择的差距仍然较大。

4. **evaluation_service中无归一化**：[evaluation_service.py#L77-L80](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00243-代码理解-1/Charmander/backend/src/services/evaluation_service.py#L77-L80) 评估可微网络时直接使用raw state，未加载模型中保存的state_mean/std进行归一化，评估结果与训练时的性能不可比。
