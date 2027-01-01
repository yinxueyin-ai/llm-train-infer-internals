# SGLang：以前缀复用为中心的推理引擎

SGLang 和 vLLM 解决同一个问题，但出发点不同。它把所有请求的前缀放进一棵 radix 树，调度、准入、淘汰都围绕这棵树做决定。另外它对 RL 场景的接口给得比较细，slime 默认就用它。

下文的路径都在 `python/sglang/srt/` 下。

## 1. 进程结构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/sglang-process-dark.svg">
    <img alt="SGLang 进程结构：TokenizerManager、Scheduler、Detokenizer 组成一个环" src="images/sglang-process-light.svg">
  </picture>
</p>

三个进程形成一个环：[`TokenizerManager`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/tokenizer_manager.py#L819-L6697) → [`Scheduler`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler.py#L617-L8847) → [`DetokenizerManager`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/detokenizer_manager.py#L80-L508) → 回到 TokenizerManager。启动逻辑在 [`Engine`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/entrypoints/engine.py#L272-L2062)。

和 vLLM 的一个明显区别：**调度器和模型执行在同一个进程里**，每个 TP rank 都跑一份完整的调度器。rank 0 收到请求后广播，所有 rank 各自做出同样的调度决定，因此不需要广播调度结果，但要求调度过程是确定的。

## 2. 事件循环

[`Scheduler.event_loop_normal`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler.py#L2618-L2657) 是朴素版本：收请求、组批、前向、处理结果。

默认的是 [`Scheduler.event_loop_overlap`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler.py#L2660-L2733)，把 CPU 的工作和 GPU 重叠起来：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/sglang-overlap-dark.svg">
    <img alt="普通循环中 GPU 会等待 CPU；重叠循环中 CPU 在 GPU 计算时完成上一批收尾和下一批调度" src="images/sglang-overlap-light.svg">
  </picture>
</p>

难点是批次 N+1 的输入就是批次 N 的输出，而 CPU 还没见过它。解决办法是 [`FutureMap`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/overlap_utils.py#L315-L915)：采样结果留在 GPU 的一块缓冲区里，下一批的输入只记录“去哪个位置取”，真正前向前由 [`resolve_forward_inputs`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/overlap_utils.py#L134-L181) 在 GPU 上填好。

代价是停止判断晚一步：请求可能已经输出了结束符，但下一步已经发出，多算的那个 token 要丢掉。

少数情况下不能重叠，由 [`Scheduler.should_process_last_batch_early`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler.py#L2741-L2774) 判断，例如语法约束需要先看到上一个 token。

## 3. 组批

[`Scheduler.get_next_batch_to_run`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler.py#L5568-L5715) 的逻辑：

1. 把上一个 prefill 批次并入正在生成的批次。
2. 试着组一个新的 prefill 批次，能组出来就先跑它。
3. 否则跑 decode。

所以默认情况下 prefill 和 decode 是分开的两种批次，且 **prefill 优先**。这对首 token 延迟有利，但会让正在生成的请求停顿。长 prompt 会被分块，以限制单次停顿的时间。

### 等待队列怎么排

策略定义在 [`policy.py`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/schedule_policies/policy.py)，排序由 [`SchedulePlanner`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/schedule_policies/planner.py#L90-L644) 完成。有代表性的是 LPM：已缓存前缀最长的先跑，趁缓存还在时用掉。这是调度和缓存联动的关键，也是 SGLang 论文的主要观点之一。它不是默认值，默认是先来先服务（`fcfs`）。排序需要对每个请求查树，所以队列超过 128 个时只对排在最前面的 128 个做匹配，其余保持到达顺序。

### 准入：给将来的输出留多少空间

[`PrefillAdder`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L209-L1564) 决定这一批能放进多少请求。它不仅看 prompt，还要给所有正在跑的请求预留将来输出的空间。

按 `max_new_tokens` 全额预留太保守，因为大多数请求会提前结束。于是用一个比例 `new_token_ratio` 打折（[`DecodeTokenEstimator`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler_components/decode_token_estimator.py#L29-L88)）：

- 初始 0.7，随着每步 decode 线性下降，600 步后降到 0.7 × 0.14，约 0.1。这些数都可以用环境变量改。
- 一旦发生回退，按实际已生成的比例重新估计，一般会升高，变得保守。
- 空闲时回到初始值。

本质是一个反馈控制：没出事就逐渐激进，出事就收紧。

### 显存不够时：回退

decode 前 [`Scheduler._resolve_decode_pressure`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler.py#L6755-L6780) 检查空间。不够就挑请求回退，释放 KV 并放回等待队列。挑选顺序在 [`decode_retraction_order`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/schedule_batch.py#L262-L298)：**已生成最少的先回退**，同样多时输入最长的先回退。理由是损失的计算最少、腾出的空间最多。

## 4. Radix 缓存

默认实现是 [`UnifiedRadixCache`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/mem_cache/unified_radix_cache.py#L284-L6846)，树的核心是 Rust（[`unified_tree_core.rs`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/rust/sglang-radix-tree/src/unified_tree_core.rs)）。网上很多讲解针对的是早期 Python 版的 `RadixCache`，读的时候要注意区分。

基本操作：

| 操作 | 位置 | 说明 |
| --- | --- | --- |
| 匹配 | [`UnifiedRadixCache.match_prefix`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/mem_cache/unified_radix_cache.py#L859-L874) | 从根往下走，停在边中间时把节点分裂成两段 |
| 插入 | [`UnifiedRadixCache.insert`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/mem_cache/unified_radix_cache.py#L998-L1027) | 请求结束后把它的 KV 交给树，已存在的部分是重复的，释放掉 |
| 加锁 | [`UnifiedRadixCache.inc_lock_ref`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/mem_cache/unified_radix_cache.py#L1753-L1758) | 正在使用的路径不能淘汰 |
| 淘汰 | [`UnifiedRadixCache.evict`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/mem_cache/unified_radix_cache.py#L1030-L1033) | 从没有锁的叶子开始，保证不会留下断开的后缀 |

节点结构见 [`Node`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/rust/sglang-radix-tree/src/node.rs#L238-L294)。一个节点保存一段 token 和对应的 KV 位置，而且是**按组件、按层级**分别保存：

- 组件：普通 attention、滑动窗口、Mamba 状态。它们可复用的条件不同，例如 Mamba 状态只能在存了快照的位置复用。“Unified” 指的就是用一棵树管理所有类型。
- 层级：显存、内存、外部存储。显存淘汰后，KV 可以留在内存里，之后再加载回来（[`UnifiedRadixCache.init_load_back`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/mem_cache/unified_radix_cache.py#L6036-L6105)），这就是 HiCache。

## 5. 执行

[`TpModelWorker.forward_batch_generation`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/tp_worker.py#L589-L767) 调用 [`ModelRunner.forward`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/model_executor/model_runner.py#L2276-L2394)，再由 [`ModelRunner.sample`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/model_executor/model_runner.py#L2583-L2620) 采样。执行方式依次尝试：decode 用 CUDA graph；prefill 用分段的 CUDA graph；都不适用就普通执行。

## 6. 给 RL 用的接口

### 暂停的三种模式

定义在 [`PauseGenerationReqInput`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/io_struct.py#L2350-L2370)：

| 模式 | 正在跑的请求 | 旧 KV | 恢复后 |
| --- | --- | --- | --- |
| `abort` | 中止，返回已生成的部分 | 可清 | 客户端自己重新提交 |
| `in_place` | 原地冻结 | 保留，清缓存会失败 | 用**旧 KV 加新权重**继续 |
| `retract` | 放回等待队列 | 可清 | 用新权重重算前缀再继续 |

`in_place` 最快，但 KV 和权重来自不同版本，输出不严格等于任何一个版本的策略。`retract` 干净但要重算。实现见 [`Scheduler.pause_generation`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler.py#L8292-L8330)，`abort` 则在 [`TokenizerManager.pause_generation`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/tokenizer_manager.py#L4480-L4495) 处理。

### 权重更新

[`weight_updater.py`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler_components/weight_updater.py) 支持三种来源：磁盘、分布式广播、共享显存。多次更新用 `begin_weight_update` 和 `end_weight_update` 包起来，后者负责量化重排之类的收尾。

如果要求清缓存，但还有请求在跑，更新会返回失败，提示“权重已更新但缓存没清”。这正是上面三种模式存在的原因。

同一个文件里还有 `release_memory_occupation` 和 `resume_memory_occupation`，按 `weights`、`kv_cache`、`cuda_graph` 分别释放和恢复显存，供训推共卡时使用。

## 没有读的部分

PD 分离、投机解码、路由器（sgl-router）、DP 控制器细节、多模态。

---

<div align="center">

← [vLLM](02-vllm.md) &nbsp;·&nbsp; [目录](../README.md) &nbsp;·&nbsp; [TensorRT-LLM](08-tensorrt-llm.md) →

</div>
