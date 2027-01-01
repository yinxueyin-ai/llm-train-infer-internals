# slime：Megatron 加 SGLang 的直连 RL 框架

slime 选了和 verl 相反的路：不抽象后端，训练固定用 Megatron，推理固定用 SGLang，两边的参数直接透传。换来的是代码短，从主循环到 loss 可以一路读下去。想搞懂“RL 后训练到底在做什么”，建议先读它。

## 1. 主循环

[`train.py`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/train.py) 里的循环可以直接当流程图看：

```mermaid
flowchart TD
    Z[启动: 先同步一次权重<br/>保证推理引擎和训练模型一致] --> A
    A[rollout_manager.generate<br/>生成一批带奖励的样本] --> B[可选: 推理引擎让出显存]
    B --> C{有 critic?}
    C -->|有| D[critic 先算 value 并训练<br/>value 传给 actor]
    C -->|没有| E
    D --> E[actor 训练]
    E --> F[按周期存档]
    F --> G[训练侧让出显存]
    G --> H[恢复推理权重显存]
    H --> I[暂停准入, 同步权重, 恢复准入]
    I --> J[恢复 KV 显存]
    J --> A
```

- 共卡时靠“让出”和“恢复”错开显存，先恢复权重、同步完再恢复 KV，道理和 verl 一样。
- 第一次同步在训练之前，所以推理引擎启动时加载什么权重不重要。
- 训练失败时不会拆掉推理服务，只断开训练进程，方便人工重启后接着用（[`ServingCluster`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/ray/serving.py#L35-L334)）。

## 2. 角色

| 角色 | 类 | 说明 |
| --- | --- | --- |
| 训练组 | [`RayTrainGroup`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/ray/actor_group.py#L16-L295) | 每张卡一个 Ray actor |
| 训练 actor | [`MegatronTrainRayActor`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/actor.py#L63-L722) | 持有 Megatron 模型和优化器 |
| 生成管理 | [`RolloutManager`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/ray/rollout.py#L36-L573) | 调用生成函数、把样本转成训练数据 |
| 推理引擎 | [`SGLangEngine`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/sglang_utils/sglang_engine.py#L132-L575) | 包一个 SGLang 服务 |

卡的分配在 [`create_placement_groups`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/ray/placement_group.py#L123-L154)，共卡还是分开部署，在这里就是给两组角色同一段还是不同段的卡。

## 3. 生成

默认实现是 [`generate_rollout_async`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/rollout/sglang_rollout.py#L493-L615)：

1. 按 `over_sampling_batch_size` 多派发一些 prompt。
2. 谁先完成先收谁。可选的动态过滤会丢掉没有训练价值的组，例如同一个 prompt 的全部回答得分相同。
3. 收够一批就中止剩下的。开启 partial rollout 时，半截的样本放回缓冲区，下一轮接着生成。

第 1 和第 3 步合起来解决长尾问题，和 verl 的共卡异步模式目的相同。

单条请求在 [`generate`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/rollout/sglang_rollout.py#L159-L256)：**发送的是 token id，收到的也是 token id 和 log prob**。不经过文本，是因为文本再分词的结果可能和生成时不同，那样 log prob 就对不上了。

可以用 `--custom-generate-function-path` 换掉这个函数，多轮对话和工具调用都这样接入。这也是 slime 的扩展方式：不提供抽象类，只提供可替换的函数路径。

### 全异步

[`AsyncRolloutWorker`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/rollout/fully_async_rollout.py#L82-L275) 在后台线程里持续生成，训练侧只从队列里取。队列里积压的完成样本达到并发上限时就停止派发，避免生成过多的旧策略样本。

## 4. 样本变成训练数据

[`BatchBuilder`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/data/batch_builder.py#L31-L530) 做三件事：

- **奖励归一化**（[`BatchBuilder._post_process_rewards`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/data/batch_builder.py#L207-L254)）：GRPO 的优势就是在这里算的，即同一个 prompt 的多个回答，奖励减均值，可选再除以标准差。一次 rollout 可能切成多段训练样本，统计时只算一次，再复制给每一段，否则长轨迹会被重复计权。
- **转换**（[`BatchBuilder.convert`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/data/batch_builder.py#L256-L443)）：变成张量需要的字段。
- **按 DP 切分**（[`BatchBuilder.split_by_dp`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/data/batch_builder.py#L445-L530)）。

## 5. 训练

[`MegatronTrainRayActor.train_actor`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/actor.py#L450-L599) 的顺序：

1. 切到参考模型，算 `ref_log_probs`（需要时）。
2. 切回 actor，用**更新前**的权重算 `log_probs`。如果能在训练前向里复用，就省掉这一遍。
3. 算优势和回报（[`compute_advantages_and_returns`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/loss.py#L725-L901)）。
4. 训练若干步。
5. 把新权重备份到 CPU。

“切模型”是指 GPU 上只有一份模型，actor、参考模型和教师模型的权重存在 CPU，用哪个拷哪个。

### 和 Megatron 的接口

[`setup_model_and_optimizer`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/model.py#L285-L343) 直接用 Megatron 的 `get_model` 和 `get_megatron_optimizer`；[`train_one_step`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/model.py#L534-L730) 直接用 `get_forward_backward_func`。slime 自己写的只有 `forward_step` 和 loss。

loss 在 [`policy_loss_function`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/loss.py#L1132-L1389)，PPO 裁剪、GSPO、CISPO 的公式在 [`ppo_utils.py`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/utils/ppo_utils.py)。

### 一个容易踩坑的地方：loss 缩放

[`loss_function`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/loss.py#L1499-L1611) 在返回前乘了几个系数，乍看很奇怪。对照 Megatron 就清楚了。按样本平均时：

- Megatron 会把 loss 除以 `num_microbatches`，DDP 又会在 DP × CP 个 rank 上取平均。
- RL 里每个 micro-batch 的样本数可以不同，真正想要的是“所有样本之和除以全局样本数”。
- 所以 slime 先乘上 `num_microbatches` 和 DP × CP 的大小，把这两次平均抵消，再除以全局样本数。

## 6. 权重同步

[`create_weight_updater`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/update_weight/__init__.py#L10-L56) 按部署方式选实现：

| 场景 | 实现 | 传输 |
| --- | --- | --- |
| 训推共卡 | [`UpdateWeightFromTensor`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L52-L375) | CUDA IPC，同卡共享显存，不拷贝到 CPU |
| 分开部署 | [`UpdateWeightFromDistributed`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py#L26-L275) | NCCL 广播 |
| 走文件系统 | 完整写盘，或只写增量 | 磁盘 |

分开部署的过程：

```mermaid
sequenceDiagram
    participant T as 训练侧 rank 0
    participant S as 每个 PP 段的发送 rank
    participant E as SGLang 引擎
    T->>E: pause_generation（abort 或 in_place）
    opt 本次需要清缓存
        T->>E: flush_cache
    end
    loop 先普通参数, 再专家参数, 每次一桶
        S->>S: 收齐 TP 切片, 转成 HF 格式
        S->>E: 元数据走 Ray
        S->>E: 张量走 NCCL 广播
    end
    T->>E: continue_generation
```

两个设计点：

- **每个 PP 段各自广播。** 每段只有自己那些层，由该段里 DP 和 TP 都为 0 的 rank 收齐后直接发给引擎，不需要先汇总到一个 rank。
- **不一定每次都清 KV。** [`should_flush_cache`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/utils/weight_sync.py#L4-L13)：第一次必清，之后每隔 `flush_cache_interval` 个版本清一次；设成非正数则不再清。默认是 1，即每次都清，用 `abort` 暂停；改成其他值要求训推分卡，并且会自动换成全异步生成。不清时用 `in_place` 暂停，请求带着旧 KV 接着跑，省掉重算，代价是 KV 和权重版本不一致。这是明确的吞吐与准确性取舍。

## 版本说明

slime 的 Dockerfile 固定了 SGLang v0.5.21 和一个特定的 Megatron commit，并给两者都打了补丁。因此实际运行的组合，和本仓库另外两篇分析的 SGLang、Megatron 主干版本不同。

## 没有读的部分

各插件和示例、增量权重同步内部、路由重放的细节、容错恢复。
