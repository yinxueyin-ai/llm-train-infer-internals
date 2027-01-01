# TensorRT-LLM：PyTorch 主循环加 C++ KV 核心的推理引擎

名字里有 TensorRT，但现在的版本已经**不用 TensorRT 引擎执行模型**了。官方文档 [`tensorrt-backend-removal.md`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/docs/source/legacy/tensorrt-backend-removal.md) 说明旧后端已移除，PyTorch 是唯一的执行后端。今天读它，主要看两样东西：一个 Python 写的执行循环，和一个 C++ 写的 KV 管理核心。

> [!NOTE]
> 网上很多资料讲的是旧流程：先把模型编译成引擎文件，再加载运行。那套流程在本文分析的 commit（1.4.0rc10）里已经不存在。

## 1. 进程结构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/trtllm-process-dark.svg">
    <img alt="TensorRT-LLM 进程结构：前端进程经 ZMQ 把请求发给 rank 0，rank 0 广播给其他 rank，每个 rank 各自调度和前向" src="images/trtllm-process-light.svg">
  </picture>
</p>

- 用户接口是 [`BaseLLM`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/llm.py#L432-L2615) 和异步版本 [`AsyncLLM`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/async_llm.py#L15-L182)。
- 启动方式在 [`GenerationExecutor.create`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/engine_client/executor.py#L646-L921) 里选：默认用 MPI 拉起各个 rank（[`GenerationExecutorProxy`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/engine_client/proxy.py#L821-L5986)），也可以用 RPC 或 Ray。RL 场景用的是 Ray（[`RayExecutor`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/engine_client/ray_executor.py#L63-L1307)）。图里画的是默认方式。
- 每个 rank 都有一个完整的 [`PyExecutor`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L1201-L18601)。rank 0 收到请求后由 [`RequestBroadcaster`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/request_utils.py#L596-L857) 广播，各个 rank 各自调度，得到相同的结果。

这一点和 SGLang 相同，和 vLLM 不同：vLLM 只有一个调度器，把调度结果广播给 worker。

## 2. 执行循环

不重叠的版本 [`PyExecutor._executor_loop`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L9745-L10115) 最好读，一步是这样的：

1. 取新请求，调度出这一步的批次（[`PyExecutor._prepare_and_schedule_batch`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L8278-L8480)）。
2. 各个资源管理器为批次准备资源（[`ResourceManager.prepare_resources`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/resource_manager.py#L3453-L3470)）。
3. 前向（[`PyExecutor._forward_step`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L15972-L16190)）。
4. 发起采样（[`PyExecutor._sample_async`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L16285-L16336)）。
5. 追加 token、判断结束、返回结果（[`PyExecutor._handle_responses`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L17879-L18069)）。

KV、序列槽位、LoRA 等都实现同一个接口 [`BaseResourceManager`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/resource_manager.py#L262-L358)：前向前准备，一步后更新，请求结束时释放。要加一种新资源，实现这几个方法就行。

### 重叠循环

默认运行的是 [`PyExecutor._executor_loop_overlap`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L11091-L11602)。它先发起第 n+1 步的前向，再回头处理第 n 步的结果。上一步采样出的 token 直接留在 GPU 上，作为下一步的输入，不用先回到 CPU。

两个细节能看出重叠的代价：

- 请求是否结束要晚一步才知道，所以会多算一步，多出来的结果被丢掉。
- 下一次调度会改写主机上的页表，而 GPU 可能还在拷贝它，所以调度前要先等拷贝完成。

流水线并行有单独的循环 [`PyExecutor._executor_loop_pp`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L6428-L6827)。

## 3. 调度器

目前有两套调度器，由用哪个 KV 管理器决定。

| | V1 | V2（默认） |
| --- | --- | --- |
| 结构 | 先看容量，再看 token 预算，分两个阶段 | 一次遍历里同时决定 |
| 代码 | [`BindCapacityScheduler`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler.py#L603-L649) 加 [`PyMicroBatchScheduler`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler.py#L1559-L2046) | [`KVCacheV2Scheduler`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py#L274-L5243) |
| KV 分配 | 调度之后，在准备资源时分配 | 调度时直接分配，分不到就不进批次 |
| 状态 | 1.4 起弃用 | 配置项标为 prototype，但已是默认 |

V1 两阶段的问题是，第一阶段只能估算够不够用，真正的分配在后面。V2 让调度器直接去分配，成功与否就是答案。

### V2 的一次调度

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/trtllm-schedule-dark.svg">
    <img alt="V2 调度器的一次调度：先排生成请求，页不够时依次挂起、释放队尾请求，再用剩余预算排 prefill" src="images/trtllm-schedule-light.svg">
  </picture>
</p>

主循环是 [`KVCacheV2Scheduler._schedule_loop`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py#L1504-L2297)：

1. **先排正在生成的请求。** 每个请求扣 token 预算，并分配一步需要的 KV。
2. **页不够时先挂起队尾**（[`KVCacheV2Scheduler._try_evict_for_gen`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py#L4942-L4983)）。挂起的请求不再锁住自己的页，这些页可以挪到主机内存，恢复时再拷回来。
3. **还不够就释放队尾**（[`KVCacheV2Scheduler._try_recompute_pause_for_gen`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py#L4985-L5085)）。请求退回 prefill 状态，以后重算。已经写进前缀树的块还留着，没被覆盖的话可以命中。
4. **实在不行就挂起自己**，这个阶段到此结束。
5. **剩余预算给 prefill。** [`KVCacheV2Scheduler._try_schedule_context`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py#L2959-L3046) 先查前缀缓存，命中的 token 不占预算。

和 vLLM 相比，顺序相同，但**抢占的第一选择不同**：vLLM 直接释放，靠前缀缓存减少重算；这里优先把 KV 挪到内存。没有设置 `host_cache_size` 时，V2 会按 GPU 上 KV 的大小自动申请一层主机内存，受可用内存限制，目的就是让挂起真的能腾出空间。显式设为 0 则关闭这一层，此时挂起腾不出页，只能走第 3 步。

> [!TIP]
> `docs/source/features/kvcache.md` 写的是主机缓存默认为 0，而 V2 的代码在没有设置时会自动申请。以代码为准：[`KVCacheManagerV2`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py#L3030-L16429)。

还有一处和前缀有关的优化：几个新请求的前缀相同、但还没有缓存时，只放一个进去，其余的推迟一步，等它写完再复用，避免同一段前缀被重复计算。

长 prompt 切块由 `enable_chunked_prefill` 控制，LLM API 里**默认关闭**。关闭时，prompt 没命中缓存的部分必须一次放进剩余预算。

### 两种容量策略

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/trtllm-capacity-dark.svg">
    <img alt="两种容量策略：MAX_UTILIZATION 只占用已经写入的 KV，GUARANTEED_NO_EVICT 按最长输出预留" src="images/trtllm-capacity-light.svg">
  </picture>
</p>

- `MAX_UTILIZATION`：只为下一步分配。并发高，满了要抢占。
- `GUARANTEED_NO_EVICT`：按 `prompt + max_new_tokens` 算出请求跑完要多少块，预留够了才放进来。已经进来的请求不会被挤掉，代价是输出远短于上限时浪费容量。

这里有一个容易看错的地方：配置里 `capacity_scheduler_policy` 的默认值写的是 `GUARANTEED_NO_EVICT`，但在 V2 下，**只有显式设置它才生效**，没设置时实际按 `MAX_UTILIZATION` 运行（见 [`KVCacheV2Scheduler.__init__`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py#L327-L929) 里的注释）。并且束搜索、流水线并行等情况不支持预留，会退回 `MAX_UTILIZATION` 并打印警告。

## 4. KV 缓存

V2 分两层：Python 的 [`KVCacheManagerV2`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py#L3030-L16429) 面向请求和调度器，C++ 核心负责树、页和数据搬运。

| C++ 类 | 职责 |
| --- | --- |
| [`BlockRadixTree`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.h#L366-L470) | 前缀树，全局共享 |
| [`KvCache`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h#L271-L1015) | 一个请求的 KV，有挂起、活跃、关闭三种状态 |
| [`StorageManager`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.h#L181-L1000) | 各级存储的页池和迁移 |
| [`PerLevelEvictionController`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/evictionController.h#L163-L204) | 每一级存储各自的淘汰队列 |

**索引是前面两种做法的结合。** 结构上是树，每个节点是一个固定大小的块；查找上用哈希，子节点按 SHA-256 摘要存放，摘要包含父节点的摘要。所以它像 vLLM 一样按块匹配，又像 SGLang 一样能看到树结构。块也支持部分匹配。

源码注释里特别说明了为什么必须用 SHA-256：命中时通常不再比对 token，一旦哈希碰撞，就会用到别人的 KV。多租户隔离靠的 `cache_salt` 也依赖这一点。

**淘汰分优先级。** [`PrioritizedEvictionPolicy`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/evictionController.h#L100-L156) 给每个优先级一条 LRU 队列，从最低的开始淘汰。优先级是 0 到 100，默认 35，用户可以按 token 区间设置，例如把系统提示词设高一些。

**多级存储。** GPU、主机内存、磁盘、远端可以依次作为下一级。页被淘汰时先看能不能挪到下一级，不能才丢弃。滑动窗口层、Mamba 状态和普通注意力的页大小和生命周期不同，所以分开建池。

## 5. 执行和 CUDA graph

[`ModelEngine`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/model_engine.py#L145-L1429) 负责加载模型和管理生命周期，实际前向交给 [`DecoderRunner`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py#L229-L1780)。

[`CUDAGraphRunner`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py#L413-L2761) 的作用是把一次前向里的 GPU 命令录下来，以后直接重放，省掉 Python 和 PyTorch 逐个算子下发的开销。限制是形状必须固定，所以：

- 默认**只用于纯生成的批次**。生成时每个请求固定 1 个 token，形状只取决于批大小。
- 事先为一组批大小各录一张图，由 [`KeyType`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py#L145-L171) 区分。开启补齐后，请求数不够时补空请求，凑到最近的一档。
- prefill 的长度变化大，相应的图需要另外开启（`prefill_cuda_graph_backend`，默认关闭）。

## 6. 给 RL 用的接口

verl 可以用 TensorRT-LLM 做推理后端，这里把两边连起来看。

**执行边界。** 所有会改动权重或显存的操作都经过 [`PyExecutor.control_action`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/_torch/pyexecutor/py_executor.py#L10933-L11016)。默认先等引擎里的请求全部结束，再在两步之间执行，期间没有前向在跑。

**暂停。** [`AsyncLLM.pause_generation`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/async_llm.py#L157-L165) 中止所有在途请求，等引擎空闲后返回，相当于 vLLM 的 `abort` 模式。

**让出显存。** [`AsyncLLM.release`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/async_llm.py#L75-L96) 和 [`AsyncLLM.resume`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/async_llm.py#L98-L114) 按标签释放和恢复，例如 `model_weights`、`kv_cache`。释放的是物理显存，虚拟地址保留，所以恢复后指针仍然有效。每个标签可以选择恢复时还原内容还是丢弃。

**更新权重。** 以 verl 的共卡路径为例：

1. 每个训练 rank 把参数攒成桶，导出 CUDA IPC 句柄，汇总到主 rank（[`ServerAdapter.update_weights`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/rollout/trtllm/trtllm_rollout.py#L442-L524)）。
2. 主 rank 通过 HTTP 把句柄发给推理服务，张量本身不经过网络。
3. 每个推理 worker 按自己那张卡的 UUID 取句柄，还原成张量，写入模型（[`WorkerExtension.update_weights`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/rlhf_utils.py#L436-L523)）。
4. 所有桶发完后再发一次空更新表示收尾：做加载后的处理，清掉前缀缓存。

verl 启动它时显式设置了 `MAX_UTILIZATION`，并让权重和 KV 在恢复时都不还原内容，因为马上就会写入新权重（[`TRTLLMHttpServer.launch_server`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/rollout/trtllm/trtllm_async_server.py#L182-L304)）。

> [!WARNING]
> 本文分析的 verl 和 TensorRT-LLM 是各自主干的版本，不保证能直接搭配。verl 源码里有几处注释说明，它依赖的是较早的 TensorRT-LLM 版本。

## 没有读的部分

PD 分离和 KV 传输、投机解码、LoRA、多模态、稀疏注意力、专家负载均衡、量化、`torch.compile` 集成，以及 V1 的 C++ KV 管理器内部实现。自定义注意力和通信算子的 C++ 与 CUDA 内核也没有读。

---

<div align="center">

← [SGLang](03-sglang.md) &nbsp;·&nbsp; [目录](../README.md) &nbsp;·&nbsp; [对比：调度与 KV 缓存](06-scheduler-and-kv-cache.md) →

</div>
