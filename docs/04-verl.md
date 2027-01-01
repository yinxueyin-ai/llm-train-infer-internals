# verl：单驱动进程加可插拔后端的 RL 框架

verl 的思路是：用一个普通的 Python 进程写出 PPO 的流程，看起来像单机代码；真正的计算分发给很多 GPU worker。训练后端（FSDP、Megatron 等）和推理后端（vLLM、SGLang 等）都可以换。

提醒一点：这个版本的结构和网上多数教程不同。原来的 `RayPPOTrainer` 已经移除，现在是 `trainer/ppo/v1/` 下的一组 trainer，数据也不再经过驱动进程。

## 1. 总体结构

```mermaid
flowchart TB
    subgraph DR[驱动进程]
        TR[PPOTrainer<br/>只拿到元数据 KVBatchMeta]
    end
    TQ[(TransferQueue<br/>存放所有张量)]
    subgraph AL[AgentLoopWorker 若干]
        A[多轮对话, 调工具, 算奖励]
    end
    subgraph RO[推理副本]
        V[vLLM 或 SGLang]
    end
    subgraph GW[GPU worker 组]
        E[BaseEngine<br/>FSDP / Megatron 等]
    end
    TR -->|派发 prompt| AL
    A <-->|token 进, token 出| V
    A -->|写轨迹| TQ
    TR -->|下发 keys| GW
    E <-->|按 key 取张量, 写回结果| TQ
    GW -->|checkpoint engine 同步权重| RO
```

入口 [`main_ppo.py`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/main_ppo.py) 初始化 TransferQueue，再按 `trainer.v1.trainer_mode` 选择 trainer。

## 2. 一步 PPO 的流程

[`PPOTrainer._step_once`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/trainer_base.py#L711-L763) 几乎就是算法伪代码：

```mermaid
flowchart TD
    A[从回放区取一批完整轨迹] --> B[可选: 共卡的奖励模型打分]
    B --> C[_compute_old_log_prob<br/>用当前 actor 重算 log prob]
    C --> D[可选: _compute_ref_log_prob]
    D --> E[可选: _compute_values]
    E --> F[_compute_advantage]
    F --> G[可选: _update_critic]
    G --> H[_update_actor<br/>过了 critic 预热期才做]
    H --> I[on_step_end: 同步权重]
```

每一步都是同一个模式：驱动进程把 keys 发给 worker 组，worker 从 TransferQueue 取自己那份张量，算完把新字段写回去。

- [`PPOTrainer._compute_old_log_prob`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/trainer_base.py#L1845-L1912)：推理引擎返回的 log prob 和训练引擎算的有数值差异，所以默认重算一遍。也可以选择 bypass 模式，直接用推理引擎的值。
- [`PPOTrainer._compute_advantage`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/trainer_base.py#L1977-L2051)：这一步在驱动进程上算，因为只涉及标量序列，不需要 GPU 模型。推理和训练策略不一致时的重要性采样修正也在这里。

算法本身在 [`core_algos.py`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/core_algos.py)，用注册表登记优势估计和策略损失（[`register_adv_est`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/core_algos.py#L148-L166)、[`register_policy_loss`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/core_algos.py#L74-L94)），加新算法不用改 trainer。

## 3. 三种运行模式

基类把流程固定，只在 `on_sample_end`、`on_step_end` 等位置留钩子，三种模式就是三组钩子：

| 模式 | 卡怎么分 | 取完样本后 | 训练完一步后 |
| --- | --- | --- | --- |
| [`PPOTrainerSync`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/trainer_sync.py#L25-L44) | 训推共卡 | 推理副本睡眠，让出显存 | 同步权重并唤醒 |
| [`PPOTrainerColocateAsync`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/trainer_colocate_async.py#L20-L47) | 训推共卡 | 中止未完成的请求，再睡眠 | 同步权重，恢复生成 |
| [`PPOTrainerSeparateAsync`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/trainer_separate_async.py#L45-L465) | 推理有独立的卡 | 推理不停 | 把新权重推给推理池 |

第二种解决的是同步模式的长尾问题：一批里最慢的几条轨迹会让所有卡等待。这里样本够了就中止其余的，已经生成的部分不丢，下一轮接着生成。

第三种还支持混合副本：训练卡空闲时临时切去做推理。[`PPOTrainerSeparateAsync.on_step_end`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/trainer_separate_async.py#L371-L440) 会估计“还差多少样本、每个样本要等多久”，收益大于切换成本才切。

### 中断对上层不可见

[`FullyAsyncLLMServerClient`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/rollout/llm_server.py#L251-L483) 是关键：请求被中止时，它把 prompt 和已生成的 token 拼起来重新提交，循环直到真正结束，并保证总长度预算不被重复计算。写 agent 逻辑的人感觉不到中途换过权重。

代价是同一条回答的前后两段可能来自不同版本的策略。

## 4. 采样和数据流

[`StreamingDataloader`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/streaming_dataloader.py#L107-L778) 同时承担数据集读取和回放区的角色。

- 同步：派发刚好一批，轮询直到完成，不留在途请求。
- 异步（[`StreamingDataloaderAsync`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/streaming_dataloader.py#L802-L1363)）：维持一个水位，样本不够就补充派发，默认水位 2 批，最多 4 批在途；版本太旧的样本会被清掉。

轨迹的 key 是 `{uid}_{session}_{index}`（[`tq_schema.py`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/tq_schema.py)）：一个 prompt 采样多次是多个 session，一次多轮对话可能切出多条训练样本。[`AgentLoopWorkerTQ`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/agent_loop_tq.py#L57-L289) 保证先写完所有轨迹，再写完成标记，所以读的一方看到完成就一定能取到完整数据。

单条轨迹的生成逻辑由 [`AgentLoopBase`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/experimental/agent_loop/agent_loop.py#L241-L529) 的子类实现，工具调用和多轮对话都在这一层。

## 5. 单驱动是怎么做到的

驱动进程里写的是 `self.actor_rollout_wg.compute_log_prob(batch)`，像本地调用，实际会分发到所有 rank。实现靠一个装饰器 [`register`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/single_controller/base/decorator.py#L473-L547)：worker 的方法声明自己的分发方式，[`RayWorkerGroup`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/single_controller/ray/base.py#L433-L946) 绑定方法时自动套上“切分、远程调用、收集”。

例如按 mesh 分发（[`dispatch_nd_compute`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/single_controller/base/decorator.py#L173-L215)）：同一个 DP 分片里的 TP、PP rank 收到相同的数据；收集时（[`collect_nd_compute`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/single_controller/base/decorator.py#L218-L228)）只取每个分片里负责输出的那个 rank。

[`create_colocated_worker_cls`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/single_controller/ray/base.py#L1024-L1065) 把多个角色合并进同一个进程，这样 actor 和 critic 可以共卡而不用重复占用 CUDA 上下文。

## 6. 训练后端

[`BaseEngine`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/engine/base.py#L29-L327) 定义统一接口，[`BaseEngine.train_batch`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/engine/base.py#L112-L129) 就是清梯度、前向反向、优化器更新三步。各后端用 [`EngineRegistry`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/engine/base.py#L369-L516) 注册。

Megatron 后端（[`transformer_impl.py`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/engine/megatron/transformer_impl.py)）调用的正是 Megatron 的 `get_forward_backward_func`，所以 [第一篇](01-megatron.md) 里的流水线逻辑在这里完全适用。

worker 分两层：[`TrainingWorker`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/engine_workers.py#L119-L506) 包一个引擎，[`ActorRolloutRefWorker`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/engine_workers.py#L509-L980) 组合 actor、参考模型和推理副本。

## 7. 权重同步

[`ActorRolloutRefWorker.update_weights`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/engine_workers.py#L848-L968) 有两条路：

**共卡，默认的 `naive`**：

1. 恢复推理引擎的权重显存，此时 KV 还没有分配。
2. 训练引擎逐个张量产出 HF 格式的权重，直接写进推理引擎。
3. 训练模型挪到 CPU。
4. 最后才恢复 KV 缓存。

顺序是精心安排的，为的是让训练权重、推理权重和 KV 三者不同时占满显存。

**分离部署**：走 [`CheckpointEngine`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/checkpoint_engine/base.py#L127-L254)，后端有 NCCL、NIXL、Mooncake 等。流程在 [`CheckpointEngineManager.submit_update`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/checkpoint_engine/base.py#L981-L1025)：

```mermaid
sequenceDiagram
    participant M as 管理者
    participant T as 训练 worker
    participant R as 推理副本
    M->>R: 中止请求, 释放 KV
    M->>T: 建立传输组
    M->>R: 建立传输组
    T->>R: 发送权重
    M->>R: 恢复 KV, 恢复生成
```

这是耦合型后端的顺序。支持“先发布再消费”的后端，可以先把权重发布出去，最后才中止请求，停顿更短。

## 没有读的部分

各 checkpoint engine 后端内部、TransferQueue 自身的实现、蒸馏、LoRA 细节、NPU 适配。
