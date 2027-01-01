# Megatron-LM：训练底座

Megatron 解决的问题是：一个模型放不进一张卡、一个 batch 也算不完时，怎么把它切到很多卡上，并且让通信尽量躲在计算后面。后面两个 RL 框架都会用到它：slime 直接调用它的函数，verl 把它当作可选的训练后端之一。

读的时候抓三个问题就够了：

1. 卡是怎么分组的（`parallel_state`）。
2. 一个 micro-batch 在流水线里怎么走（`schedules`）。
3. 梯度算出来之后，什么时候、在哪个组里同步（`distributed` 和 `optimizer`）。

## 1. 一步训练的流程

入口是 [`pretrain_gpt.py`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/pretrain_gpt.py)，它只提供三样东西：怎么建模型、怎么取数据、怎么做一次前向（[`forward_step`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/pretrain_gpt.py#L213-L346)）。主流程在 [`pretrain`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/training/training.py#L1408-L2098)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/megatron-step-dark.svg">
    <img alt="Megatron 一步训练：初始化后循环执行清梯度、前向反向、梯度收尾、优化器更新、日志存档" src="images/megatron-step-light.svg">
  </picture>
</p>

对应代码：

| 步骤 | 位置 |
| --- | --- |
| 建模型并包装 | [`get_model`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/training/training.py#L2333-L2555)、[`setup_model_and_optimizer`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/training/training.py#L2602-L3052) |
| 循环 | [`train`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/training/training.py#L4795-L5743) |
| 单步 | [`train_step`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/training/training.py#L3283-L3639) |
| 存档与退出判断 | [`checkpoint_and_decide_exit`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/training/training.py#L4639-L4762) |

`forward_step` 返回的不是 loss，而是 `(output_tensor, loss_func)`。原因是流水线并行下只有最后一段才有 logits，其他段返回的是要发给下一段的 hidden states，所以 loss 函数必须延迟到调度器里、确认是最后一段时再调用。slime 的训练代码沿用的就是这个约定。

## 2. 进程组：所有并行方式的地基

[`initialize_model_parallel`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/parallel_state.py#L749-L1842) 根据 TP、PP、DP、CP、EP 的大小，把全部 rank 排成一个多维网格，再沿每个维度切出通信组。默认顺序是 `tp-cp-ep-dp-pp`，越靠左的维度 rank 越相邻。

这个顺序是一个性能决定：TP 每层都要通信，所以让它的 rank 编号连续，通常落在同一台机器内；PP 只在段的边界通信，可以跨机器。

具体的分组计算在 [`RankGenerator`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/parallel_state.py#L559-L649) 和 [`generate_masked_orthogonal_rank_groups`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/parallel_state.py#L338-L444)：给一个掩码，例如“只选 dp 维”，就得到所有沿 dp 方向的组。同一个 `RankGenerator` 里 EP 和 CP 不能同时大于 1，因此代码给普通参数和专家参数各建了一个生成器。

| 维度 | 切什么 | 主要通信 |
| --- | --- | --- |
| TP | 单个矩阵 | 每层 all-reduce，或序列并行下的 all-gather 与 reduce-scatter |
| PP | 层 | 相邻段点对点收发 |
| DP | batch | 梯度 all-reduce 或 reduce-scatter |
| CP | 序列长度 | 由具体的 attention 后端决定 |
| EP | 专家 | token 派发的 all-to-all 等 |

## 3. 流水线调度

[`get_forward_backward_func`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/pipeline_parallel/schedules.py#L54-L193) 按配置三选一：

- 没有 PP：[`forward_backward_no_pipelining`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/pipeline_parallel/schedules.py#L767-L929)，就是普通的梯度累加。
- 有 PP：[`forward_backward_pipelining_without_interleaving`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/pipeline_parallel/schedules.py#L2220-L2602)，1F1B。
- PP 加虚拟段：[`forward_backward_pipelining_with_interleaving`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/pipeline_parallel/schedules.py#L1057-L2157)。

1F1B 分三段：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/megatron-1f1b-dark.svg">
    <img alt="1F1B 流水线时间表：4 段、6 个 micro-batch，先预热前向，再一前一反，最后收尾反向" src="images/megatron-1f1b-light.svg">
  </picture>
</p>

1. **预热**：只做前向。第 `r` 段预热 `pp - r - 1` 个 micro-batch，把后面的段喂满。
2. **稳态**：一次前向配一次反向。好处是同时存活的激活数量被预热数限制住，不随 micro-batch 总数增长。
3. **收尾**：把剩下的反向做完。

发送完 hidden states 之后，[`deallocate_output_tensor`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/pipeline_parallel/schedules.py#L196-L226) 会把张量的数据替换成一个元素，只保留计算图节点（需要开启 `deallocate_pipeline_outputs`）。激活已经在下一段手里，本段只需要图来做反向。

交错版本把每段再切成多个 chunk 轮流放置，缩短流水线气泡，代价是通信次数更多，预热数也更复杂，见 [`get_pp_rank_microbatches`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/pipeline_parallel/schedules.py#L967-L1024)。

梯度同步只在最后一个 micro-batch 打开，前面的都在 `no_sync` 里累加。

## 4. 张量并行层

三个基本层在 [`layers.py`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/layers.py)：

- [`VocabParallelEmbedding`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/layers.py#L356-L559)：按词表切。
- [`ColumnParallelLinear`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/layers.py#L1096-L1517)：按输出维切，用在 QKV 和 MLP 的第一层。
- [`RowParallelLinear`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/layers.py#L1520-L1809)：按输入维切，用在输出投影和 MLP 的第二层。

Column 接 Row 是固定搭配：中间结果保持切开状态，不用通信，只在 Row 的输出处合并一次。

通信都写成自定义 autograd 函数，前向和反向成对出现（[`mappings.py`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/mappings.py)）：

| 函数 | 前向 | 反向 |
| --- | --- | --- |
| [`_CopyToModelParallelRegion`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/mappings.py#L221-L238) | 恒等 | all-reduce |
| [`_ReduceFromModelParallelRegion`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/mappings.py#L241-L262) | all-reduce | 恒等 |
| [`_GatherFromSequenceParallelRegion`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/mappings.py#L325-L377) | all-gather | reduce-scatter（或切分） |
| [`_ReduceScatterToSequenceParallelRegion`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/mappings.py#L380-L413) | reduce-scatter | all-gather |

最值得细读的是 [`LinearWithGradAccumulationAndAsyncCommunication`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/tensor_parallel/layers.py#L758-L972)。开启序列并行时，它的反向把通信和矩阵乘叠在一起：

- 异步 all-gather 输入，同时计算对输入的梯度。
- 异步 reduce-scatter 对输入的梯度，同时计算对权重的梯度。
- 权重梯度可以直接累加进 `main_grad`，省掉一次临时分配和一次加法。

## 5. 梯度同步：bucket 和重叠

[`DistributedDataParallel`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/distributed/distributed_data_parallel.py#L88-L950) 不是 PyTorch 自带的 DDP。它把所有参数的梯度放进几块连续内存，再切成 bucket。

- 反向钩子 [`DistributedDataParallel._make_backward_post_hook`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/distributed/distributed_data_parallel.py#L696-L731)：某个参数的梯度算完后，加进 `main_grad`，并登记为就绪。
- [`_ParamAndGradBucketGroup.register_grad_ready`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/distributed/param_and_grad_buffer.py#L910-L932)：一组 bucket 里的参数全部就绪后，立刻发起异步同步，此时前面的层还在反向。
- [`_ParamAndGradBucketGroup.start_grad_sync`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/distributed/param_and_grad_buffer.py#L655-L828)：用分布式优化器时做 reduce-scatter，否则做 all-reduce。

重叠由 `overlap_grad_reduce` 和 `overlap_param_gather` 两个开关控制，在 DDP 配置类里默认都是关的。

反向结束后还有收尾工作，[`finalize_model_grads`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/distributed/finalize_model_grads.py#L721-L900) 依次处理：等 DP 同步完成；同步没有被 TP 切开的参数（例如 layernorm）；同步首尾两段共享的 embedding；最后如果按 token 归一化，就用全局 token 数缩放。最后一步需要先从最后一段广播 token 数，因为只有它知道 loss mask。

## 6. 分布式优化器

[`DistributedOptimizer`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/optimizer/distrib_optimizer.py#L196-L3759) 是 ZeRO 一类的做法：每个 DP rank 只持有一段参数的优化器状态。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/megatron-optimizer-dark.svg">
    <img alt="分布式优化器：梯度 reduce-scatter 后每个 rank 只更新自己的一段，再 all-gather 参数" src="images/megatron-optimizer-light.svg">
  </picture>
</p>

- 分段计算在 [`DistributedOptimizer._build_model_gbuf_range`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/optimizer/distrib_optimizer.py#L341-L383)：直接按连续缓冲区的字节位置切，一个参数可以跨两个 rank。
- 步进在 [`MixedPrecisionOptimizer.step`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/optimizer/optimizer.py#L1090-L1126)：取梯度并反缩放、检查溢出、裁剪、内层优化器更新、写回模型参数。
- 开启 `overlap_param_gather` 后，更新完不马上 all-gather，而是推迟到下一步的前向，由每层的前向钩子等待自己那一块（[`DistributedDataParallel._make_forward_pre_hook`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/distributed/distributed_data_parallel.py#L660-L683)）。

最后一点对 RL 有影响：优化器刚更新完时，本地参数可能还不是最新的。任何要在两步之间读取参数的代码，包括存档、评估和把权重同步给推理引擎，都要先强制完成这次 all-gather。

## 7. 模型怎么拼起来

[`GPTModel`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/models/gpt/gpt_model.py#L93-L1133) 的前向分三段：embedding、[`TransformerBlock`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/transformer_block.py#L268-L887)、输出层。层内用什么 attention、什么 norm、是不是 MoE，不写死在代码里，而是用 [`ModuleSpec`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/spec_utils.py#L11-L43) 描述，由 [`build_module`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/spec_utils.py#L114-L172) 实例化。换实现只需要换 spec，不必继承和改模型类。

MoE 的前向在 [`MoELayer`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/moe/moe_layer.py#L271-L989)：路由、派发、专家计算、合并。

- [`TopKRouter`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/moe/router.py#L184-L1607) 给每个 token 选专家并计算辅助 loss。
- 派发有三种实现：[`MoEAllGatherTokenDispatcher`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/moe/token_dispatcher.py#L250-L389)、[`MoEAlltoAllTokenDispatcher`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/moe/token_dispatcher.py#L392-L982)、[`MoEFlexTokenDispatcher`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/moe/token_dispatcher.py#L2247-L2594)。
- [`TEGroupedMLP`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/transformer/moe/experts.py#L296-L1418) 把本地多个专家合并成分组矩阵乘。

## 8. 存档为什么能换并行度

存档时每个张量用 [`ShardedTensor`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/dist_checkpointing/mapping.py#L64-L299) 描述：名字、全局形状、自己在全局里的偏移、是第几个副本。加载时按新的并行配置重新计算每个 rank 需要的全局区间，再从文件里取，因此 TP 和 PP 大小可以和存档时不同。

入口：[`save`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/dist_checkpointing/serialization.py#L364-L485)、[`load`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/dist_checkpointing/serialization.py#L78-L205)，上层封装是 [`save_checkpoint`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/training/checkpointing.py#L899-L1604)、[`load_checkpoint`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/training/checkpointing.py#L3132-L4248)。

## 9. 自带的 RL 部分

仓库里也有 RL 代码（[`rl_utils.py`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/rl/rl_utils.py)），包括把训练权重换到推理用的模型上（[`swap_model_weights`](https://github.com/NVIDIA/Megatron-LM/blob/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a/megatron/core/resharding/refit.py#L428-L534)）。这部分只看了结构和注释。

## 没有读的部分

Megatron-FSDP、各种 CP attention 后端、MTP、容错训练、Mamba 和多模态模型。

---

<div align="center">

← [对比：调度与 KV 缓存](06-scheduler-and-kv-cache.md) &nbsp;·&nbsp; [目录](../README.md) &nbsp;·&nbsp; [verl](04-verl.md) →

</div>
