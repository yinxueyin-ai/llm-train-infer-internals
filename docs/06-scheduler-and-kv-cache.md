# 对比一：vLLM 和 SGLang 的调度与 KV 缓存

两者功能上已经很接近：都有前缀缓存、分块 prefill、CPU 与 GPU 重叠、分层缓存。真正的差别在默认策略和数据结构上。

## 一张表

| 问题 | vLLM | SGLang |
| --- | --- | --- |
| 调度单位 | 每个请求的 token 差额，不分阶段 | prefill 批次和 decode 批次分开 |
| 谁优先 | 正在跑的请求优先，剩余预算给新请求 | 新请求的 prefill 优先 |
| 准入时给输出留空间吗 | 不留，只要求整个 prompt 放得下 | 留，按 `new_token_ratio` 打折 |
| KV 不够时 | 抢占最晚进来的（或优先级最低的） | 回退已生成最少的 |
| 前缀索引 | 链式哈希表，块粒度 | Radix 树 |
| 淘汰 | 空闲队列即 LRU，分配时顺带淘汰 | 显式淘汰，从无锁的叶子开始 |
| 调度器在哪 | 独立进程，把结果广播给 worker | 与模型同进程，每个 rank 各自调度 |
| CPU 与 GPU 重叠 | 占位 token 加批次队列 | 占位 token 加 GPU 上的结果缓冲区 |

代码：[`Scheduler.schedule`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/sched/scheduler.py#L804-L2084) 对 [`Scheduler.get_next_batch_to_run`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/scheduler.py#L5568-L5715)；[`BlockPool`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/block_pool.py#L181-L895) 对 [`UnifiedRadixCache`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/mem_cache/unified_radix_cache.py#L284-L6846)。

## 差别一：prefill 和 decode 怎么共处

假设有 30 个请求在生成，这时来了一个 8000 token 的长 prompt，每步预算 2048。

- **vLLM**：每步先给 30 个请求各 1 个 token，剩下 2018 给长 prompt。长 prompt 大约 4 步算完，期间其他请求每步都有输出，但每步变慢。
- **SGLang 默认**：先跑 prefill 块，再考虑 decode。长 prompt 的首 token 更快，其他请求会感到停顿。

没有绝对的好坏，取决于更在意首 token 延迟还是输出间隔。SGLang 也有把两者混在一批的选项（`enable_mixed_chunk`），vLLM 也可以调预算。这里的步数是按调度规则推算的，不是测出来的。

## 差别二：乐观准入和打折准入

两者面对同一个未知数：请求会输出多长？

- **vLLM 不猜。** 放得下就进，不够了再抢占。简单，但显存紧张时可能反复抢占和重算。
- **SGLang 猜一个比例，并根据结果修正。** 抢占更少，代价是可能偏保守，没有用满显存。

抢占对象的选择也反映了同样的差别。vLLM 抢最晚进来的，维护的是先来先服务的公平性；SGLang 抢已生成最少的，最小化浪费的计算。

重算成本在两边都会被前缀缓存缓解：释放的 KV 没有被立即覆盖，请求回来时可能直接命中。

## 差别三：哈希表和 Radix 树

| | 链式哈希 | Radix 树 |
| --- | --- | --- |
| 查找 | 逐块算哈希、查表 | 沿树往下走 |
| 粒度 | 整块（默认配置下） | 页，可以小到 1 个 token |
| 淘汰顺序 | 空闲队列自然形成 | 必须先叶子后父亲，需要额外维护 |
| 能否直接看出共享结构 | 不能，只有块到块的映射 | 能，所以可以按前缀相近程度排队 |
| 实现复杂度 | 低 | 高，节点分裂、锁、多层级都要处理 |

vLLM 怎么避免“父块先被淘汰、子块还在却永远命不中”？它在释放请求时把块**倒序**放进空闲队列，尾部的块先被淘汰，效果上等同于先淘汰叶子。

Radix 树的额外信息换来了缓存感知的调度（LPM）：把前缀相同的请求排在一起跑。不过 SGLang 的默认排序是先来先服务，这项能力要主动打开。

## 差别四：CPU 与 GPU 重叠

两边想法一样：下一步的形状不依赖上一个 token 的值，只依赖“有一个 token”，所以可以提前调度。

- vLLM 用 [`AsyncScheduler`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/v1/core/sched/async_scheduler.py#L10-L62) 记录占位数，用批次队列控制在途批次。
- SGLang 用 [`FutureMap`](https://github.com/sgl-project/sglang/blob/d701c8d986b9ae9981e9c55534a82df1302777ce/python/sglang/srt/managers/overlap_utils.py#L315-L915) 记录结果在 GPU 上的位置。

两边也有同样的例外：语法约束需要先看到上一个 token，才能算出下一步允许哪些 token。

## 相关实验

[prefix-cache-replay](https://github.com/yinxueyin-ai/prefix-cache-replay) 在 CPU 上用两个框架的真实缓存代码重放公开的请求轨迹，可以看到上面这些设计在命中率上的实际差别。那个项目用的是发布版本（SGLang 1.0.1、vLLM 0.36.0），和本文分析的 commit 不同。
