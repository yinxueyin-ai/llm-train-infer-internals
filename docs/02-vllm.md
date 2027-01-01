# vLLM：统一 token 预算的推理引擎

vLLM 的主线可以用一句话概括：**调度器不区分 prefill 和 decode，只看每个请求还差多少 token 没算**。KV 缓存、抢占、分块 prefill 和投机解码都挂在这个抽象上。

本文只讲 V1 引擎（`vllm/v1/`），旧的引擎代码已经被它取代。

## 1. 进程结构

```mermaid
flowchart LR
    subgraph P0[前端进程]
        API[HTTP 服务] --> AL[AsyncLLM<br/>分词, 反分词, 停止词]
    end
    subgraph P1[EngineCore 进程]
        IO[收发线程] <--> Q[输入和输出队列]
        Q <--> LOOP[run_busy_loop<br/>调度器和 KV 管理]
    end
    subgraph P2[每张卡一个 Worker 进程]
        W[GPUModelRunner<br/>前向和采样]
    end
    AL <-->|ZMQ| IO
    LOOP <-->|共享内存 MessageQueue| W
```

- 前端：[`AsyncLLM`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/engine/async_llm.py#L111-L1629)。它的 [`AsyncLLM._run_output_handler`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/engine/async_llm.py#L908-L1005) 是一个后台任务，不断取引擎输出、反分词、分发给各个请求。
- 引擎进程：[`EngineCoreProc`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/engine/core.py#L1401-L2775)，主循环是 [`EngineCoreProc.run_busy_loop`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/engine/core.py#L1908-L1919)：先处理新请求和控制命令，再走一步引擎。
- 单机多卡时，[`MultiprocExecutor`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/executor/multiproc_executor.py#L146-L747) 给每张卡起一个进程，通过共享内存广播调度结果，只从一个 rank 收回输出。

拆进程的目的是让分词、反分词、HTTP 这些吃 CPU 的工作不占用引擎进程的 GIL，否则 GPU 会等 Python。

## 2. 引擎的一步

[`EngineCore.step`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/engine/core.py#L708-L738) 是最容易懂的版本：

```mermaid
sequenceDiagram
    participant C as EngineCore
    participant S as Scheduler
    participant W as Worker
    C->>S: schedule()
    S-->>C: SchedulerOutput（每个请求这一步算几个 token）
    C->>W: execute_model（不阻塞）
    C->>S: 计算语法约束的 bitmask
    C->>W: sample_tokens
    W-->>C: ModelRunnerOutput
    C->>S: update_from_output（追加 token, 判断停止, 释放 KV）
```

前向和采样拆成两次调用，是为了让结构化输出的掩码计算和 GPU 前向同时进行。

实际默认运行的是 [`EngineCore.step_with_batch_queue`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/engine/core.py#L770-L899)。它维护一个批次队列，优先把队列填满，填满后才等待最老的批次返回。队列长度见下一节。

## 3. 调度器

核心是 [`Scheduler.schedule`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/sched/scheduler.py#L804-L2084)。每个请求有两个数：

- `num_computed_tokens`：KV 里已经有的。
- `num_tokens_with_spec`：应该有的，等于 prompt、已生成和投机 token 之和。

调度就是让前者追上后者。新请求差几千个，正在生成的请求差 1 个，同一段代码处理，并共享一个 token 预算。

一次调度的顺序：

1. **先排 RUNNING。** 每个请求分配 `min(差额, 剩余预算)`。长 prompt 因此自然被切成多块。
2. **KV 不够就抢占。** 先来先服务策略下抢占 RUNNING 队尾，即最晚进来的；优先级策略下抢占优先级最低的。被抢占的可能就是当前请求自己，这时停止。
3. **再排 WAITING。** 前提是这一步没有发生抢占，并且没有暂停。先查前缀缓存，命中的部分直接计入 `num_computed_tokens`，再分配剩下的块。
4. **立刻推进。** [`Scheduler._update_after_schedule`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/sched/scheduler.py#L2150-L2187) 在 GPU 还没算之前就把 `num_computed_tokens` 加上去，这样下一步可以马上调度。

抢占用的是重算：[`Scheduler._preempt_request`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/sched/scheduler.py#L2102-L2148) 释放所有块，把 `num_computed_tokens` 归零，放回 WAITING 队首。代价比看上去小，因为释放的块还在前缀缓存里，没有被覆盖的话回来时可以直接命中。

准入条件值得注意：默认开启 `scheduler_reserve_full_isl`，即整个 prompt 能放下才准入，即使这一步只算其中一块。但**不为将来的输出预留空间**，放不下时靠抢占解决。SGLang 在这里的选择不同，见 [对比](06-scheduler-and-kv-cache.md)。

### 异步调度

普通调度要等上一步的 token 回来才能排下一步。[`AsyncScheduler`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/sched/async_scheduler.py#L10-L62) 的做法是先记一个占位符：上一步会产出 1 个 token，值还不知道，但位置已经确定，KV 也可以先分配。真正的 token 值留在 GPU 上，由 worker 在下一次前向前填入。

队列长度由 `max_concurrent_batches` 决定。开启异步调度时是 `pp_size + async_scheduling_depth - 1`，深度默认为 2，所以单段时同时有两个批次在途。有些情况不能提前排，例如语法约束需要先知道上一个 token，这时会推迟采样。

## 4. KV 缓存

三层结构：

| 层 | 类 | 职责 |
| --- | --- | --- |
| 对调度器的接口 | [`KVCacheManager`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/kv_cache_manager.py#L185-L1303) | 查命中、分配、释放 |
| 协调多种 KV | [`KVCacheCoordinator`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/kv_cache_coordinator.py#L97-L532) | 混合模型里不同层的 KV 类型不同，取共同命中 |
| 物理块 | [`BlockPool`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/block_pool.py#L181-L895) | 引用计数、哈希表、空闲队列 |

### 前缀缓存怎么实现

**用哈希表，不用树。** 每个写满的块有一个哈希，由“父块哈希、本块 token、附加信息”算出（[`hash_block_tokens`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/kv_cache_utils.py#L854-L884)）。因为父哈希参与计算，一个块的哈希就代表从开头到这里的整个前缀。

查找（[`FullAttentionManager.find_longest_cache_hit`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/single_type_kv_cache_manager.py#L911-L990)）因此很简单：从第一块开始逐个查表，遇到第一个没有的就停。

[`KVCacheManager.get_computed_blocks`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/kv_cache_manager.py#L477-L539) 最多只允许命中 `prompt 长度 - 1` 个 token，因为至少要算一个 token 才有 logits 可以采样。

### 淘汰

[`FreeKVCacheBlockQueue`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/kv_cache_utils.py#L251-L562) 是一个双向链表，直接用块对象自身的前后指针，所以从中间移除是 O(1)。

- 请求结束后，引用归零的块进入空闲队列，但**哈希表里的记录还在**。“空闲”和“可命中”是同时成立的。
- 再次命中时，[`BlockPool.touch`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/block_pool.py#L713-L731) 把它从队列里摘出来。
- 分配新块时从队首取，这时才清掉旧的哈希。
- [`BlockPool.free_blocks`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/block_pool.py#L737-L772) 把没有哈希的块放到队首，先被复用；有缓存的放到队尾，形成 LRU。

这套设计的优点是没有单独的淘汰过程，淘汰就是分配的副作用。

### 分配

[`KVCacheManager.allocate_slots`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/kv_cache_manager.py#L597-L889) 的步骤：算需要多少新块；空闲块不够就返回 `None`，由调度器决定抢占；够的话先保护命中的块，再分配新块，最后把写满的块登记进哈希表。

## 5. Worker

[`Worker`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/worker/gpu_worker.py#L227-L2141) 管设备、显存和权重，[`GPUModelRunner`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/worker/gpu/model_runner.py#L228-L2831) 管前向和采样。

- 启动时 [`Worker.determine_available_memory`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/worker/gpu_worker.py#L838-L1022) 先跑一次测量，用剩余显存决定 KV 块数。
- [`GPUModelRunner.execute_model`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/worker/gpu/model_runner.py#L1983-L2436) 按批次形状选完整 CUDA graph、分段 CUDA graph 或普通执行。在最后一段它不返回结果，只保存 logits 等状态。
- [`GPUModelRunner.sample_tokens`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/worker/gpu/model_runner.py#L2440-L2660) 做采样，并用单独的流把结果异步拷回 CPU，不阻塞下一次前向。

## 6. 给 RL 用的接口

**暂停**（[`EngineCoreProc.pause_scheduler`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/engine/core.py#L2597-L2643)）有三种模式：

| 模式 | 正在跑的请求 | 新请求 |
| --- | --- | --- |
| `abort` | 全部中止 | 排队等恢复 |
| `wait` | 跑完为止 | 排队等恢复 |
| `keep` | 原地冻结，恢复后继续 | 排队等恢复 |

`keep` 可以搭配是否清缓存。清的话，正在跑的请求会被抢占，恢复后用新权重重算前缀。

**睡眠**（[`EngineCore.sleep`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/engine/core.py#L1131-L1182)）把显存让给训练：0 级只暂停；1 级把权重挪到 CPU 并丢弃 KV；2 级两者都丢弃，适合马上就要写入新权重的场景。

**权重更新**分三步：[`Worker.start_weight_update`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/worker/gpu_worker.py#L1940-L1946)、若干次 [`Worker.update_weights`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/worker/gpu_worker.py#L2011-L2039)、[`Worker.finish_weight_update`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/worker/gpu_worker.py#L2064-L2089)。中途失败会把状态标记为损坏，而不是带着半新半旧的权重继续服务。

传输方式是可插拔的（[`WeightTransferEngine`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/distributed/weight_transfer/base.py#L426-L611)），例如 [`NCCLWeightTransferEngine`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/distributed/weight_transfer/nccl_engine.py#L136-L347) 用于跨机，[`ipc_engine.py`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/distributed/weight_transfer/ipc_engine.py) 用于同卡共享显存。HTTP 路由在 [`api_router.py`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/entrypoints/rl/online/api_router.py)。

## 没有读的部分

投机解码的细节、KV connector 和 PD 分离、LoRA、多模态、编译相关的图优化。
