# 对比二：一步 RL 训练，从头到尾

这一篇把前面的框架串起来，看一步 GRPO 或 PPO 里数据和权重怎么流动，以及 slime 和 verl 在每个环节的选择。

## 全景

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/rl-step-dark.svg">
    <img alt="一步 RL：生成、算奖励、组 batch、算优势、训练，新权重回到推理引擎" src="images/rl-step-light.svg">
  </picture>
</p>

| 环节 | slime | verl |
| --- | --- | --- |
| 主循环 | [`train`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/train.py#L13-L99) | [`PPOTrainer._step_once`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/trainer_base.py#L711-L763) |
| 生成 | [`generate_rollout_async`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/rollout/sglang_rollout.py#L493-L615) | [`AgentLoopWorkerTQ`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/agent_loop_tq.py#L57-L289) |
| 批数据 | [`BatchBuilder`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/data/batch_builder.py#L31-L530) | [`StreamingDataloader`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/trainer/ppo/v1/streaming_dataloader.py#L107-L778) |
| 优势 | 在训练 actor 里 | 在驱动进程里 |
| 损失 | [`policy_loss_function`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/loss.py#L1132-L1389) | [`ppo_loss`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/utils/losses.py#L71-L214) |
| 权重同步 | [`create_weight_updater`](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/backends/megatron_utils/update_weight/__init__.py#L10-L56) | [`CheckpointEngineManager`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/checkpoint_engine/base.py#L473-L1048) |

## 为什么 log prob 要算两遍

生成时推理引擎已经给了 log prob，训练前通常还要用训练引擎重算。因为两个引擎的算子、精度、批次组成都不同，同一个 token 的 log prob 会有差异。PPO 的比值 `exp(new - old)` 对这种差异敏感：权重没变时比值本应是 1。

两个框架都把它做成选项：slime 用 `use_rollout_logprobs`，verl 用 `rollout_correction` 下的 `bypass_mode`，都可以直接采用推理侧的值。verl 还提供重要性采样修正，专门处理生成策略和训练策略不一致的情况。

## 数据怎么传

- **slime**：样本是 Python 对象，由生成管理者整理成训练数据，按 DP 切好，默认经 Ray 对象存储交给训练 actor。
- **verl**：张量进 TransferQueue，驱动进程只传 key。worker 按需读取自己要的字段和行。

前者直观，容易调试。后者避免了驱动进程成为瓶颈，多模态或超长轨迹时更重要，代价是多了一个需要理解和维护的组件。

## 长尾问题和三种异步程度

一批里总有几条回答特别长。全同步时所有卡都要等它们。

| 程度 | 做法 | slime | verl | 代价 |
| --- | --- | --- | --- | --- |
| 同步 | 等全部完成 | 不多派发时 | `sync` | 卡空转 |
| 截断并续写 | 够一批就停，半截的下轮接着生成 | 多派发加 partial rollout | `colocate_async` | 一条回答跨多个策略版本 |
| 训推分离 | 推理一直跑，训练随时取 | 全异步 worker | `separate_async` | 样本更旧，要控制积压 |

控制积压的方法：slime 限制输出队列长度；verl 用水位和在途上限，并清掉过旧的样本。

## 权重同步的共同步骤

无论哪种传输方式，都是这几步：

1. 让推理引擎停在一个安全点。
2. 处理旧 KV：清掉，或明确决定保留。
3. 训练侧把切片收齐，转成 HF 格式的名字和形状。
4. 传输，推理侧按自己的 TP 方式重新切分并写入。
5. 恢复生成。

### 第 1、2 步：停下来的语义

这是最容易弄错的地方。三套名字对应关系如下：

| 含义 | SGLang | vLLM | 谁在用 |
| --- | --- | --- | --- |
| 中止，客户端自己续写 | `abort` | `abort` | slime 清缓存时；verl 的异步模式 |
| 冻结，用旧 KV 接着跑 | `in_place` | `keep`，不清缓存 | slime 不清缓存时 |
| 冻结，恢复后重算前缀 | `retract` | `keep`，清缓存 | 引擎自己提供 |
| 等全部跑完 | 无同名模式 | `wait` | |

TensorRT-LLM 只有第一种：[`AsyncLLM.pause_generation`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/async_llm.py#L157-L165) 中止全部请求并等引擎空闲。

为什么旧 KV 是问题：KV 是旧权重算出来的。用新权重接着生成，得到的分布既不是旧策略也不是新策略。而前缀缓存会让这个问题扩散：系统提示词的旧 KV 会被后来所有请求命中。所以默认都会清，slime 只在训推分卡时才允许关掉。

### 第 3、4 步：传输

| | 共卡 | 分开部署 |
| --- | --- | --- |
| slime | CUDA IPC，传句柄不传数据 | NCCL 广播，每个 PP 段各发各的 |
| verl | CUDA IPC，vLLM、SGLang、TensorRT-LLM 都是 | checkpoint engine，多种后端 |
| vLLM 原生 | [`ipc_engine.py`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/distributed/weight_transfer/ipc_engine.py) | [`nccl_engine.py`](https://github.com/vllm-project/vllm/blob/2bd4b40edc0d99aff90c8cb5eb1e98f8824eab68/vllm/distributed/weight_transfer/nccl_engine.py) |
| SGLang 原生 | `update_weights_from_tensor` | `update_weights_from_distributed` |
| TensorRT-LLM 原生 | [`WorkerExtension.update_weights`](https://github.com/NVIDIA/TensorRT-LLM/blob/4d56ff64f9b96cd56f3effe10a6750effc82b409/tensorrt_llm/llmapi/rlhf_utils.py#L436-L523) | 没有读到对应的接口 |

元数据和张量总是分开走：名字、形状、类型走 RPC，张量走高速通道。接收方必须先知道形状才能准备好缓冲区，而广播是集合操作，两边要同时进入，所以通常是 RPC 发出后不等返回就开始广播。

### 共卡时的显存顺序

训练权重、优化器状态、推理权重、KV 不能同时放下，所以顺序很重要：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/gpu-memory-dark.svg">
    <img alt="训推共卡时，推理权重、KV、训练权重、优化器状态在各阶段是否占用显存" src="images/gpu-memory-light.svg">
  </picture>
</p>

这就是推理引擎都把 `weights` 和 `kv_cache` 分成两个标签分别恢复的原因。具体哪些步骤会执行，取决于各框架的 offload 配置。

## Megatron 在两个框架里的位置

- slime 把 Megatron 当库直接用，Megatron 的参数就是 slime 的参数。Megatron 的新功能容易用上，但两者版本绑定紧，slime 需要固定 commit 并打补丁。
- verl 把它包在 [`BaseEngine`](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/verl/workers/engine/base.py#L29-L327) 后面，和 FSDP 共用一套接口。换后端容易，但每个后端都要写适配层。

选哪个，取决于更需要极致使用一个后端，还是需要在多个后端之间切换。

---

<div align="center">

← [slime](05-slime.md) &nbsp;·&nbsp; [目录](../README.md)

</div>
