<div align="center">

# 大模型训练与推理框架源码梳理

Megatron-LM · vLLM · SGLang · TensorRT-LLM · verl · slime

运行流程、核心模块的设计和实现。每个结论都链接到固定 commit 的源码，可以点进去核对。

[推理引擎](#推理引擎) · [训练](#训练和-rl-后训练) · [横向对比](#横向对比) · [版本](#分析的版本) · [局限](#范围和局限)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.svg">
    <img alt="六个框架的关系：verl 可对接多种训练和推理后端，slime 固定使用 Megatron-LM 和 SGLang" src="docs/images/overview-light.svg">
  </picture>
</p>

> [!NOTE]
> 内容来自阅读源码，**没有在 GPU 上运行过**，所以没有性能数字。关于性能的说法是从代码逻辑推断的。

## 目录

### 推理引擎

| 文档 | 回答的问题 |
| :-- | :-- |
| **[vLLM](docs/02-vllm.md)** | 一个 token 预算怎么统一 prefill、decode 和抢占？ |
| **[SGLang](docs/03-sglang.md)** | 前缀复用怎么影响调度和准入？ |
| **[TensorRT-LLM](docs/08-tensorrt-llm.md)** | 去掉 TensorRT 后端之后，它是怎么工作的？ |

### 训练和 RL 后训练

| 文档 | 回答的问题 |
| :-- | :-- |
| **[Megatron-LM](docs/01-megatron.md)** | 模型怎么切到多张卡？通信怎么藏到计算后面？ |
| **[verl](docs/04-verl.md)** | 怎么用一个驱动进程指挥很多 GPU？后端怎么做到可换？ |
| **[slime](docs/05-slime.md)** | 最短的 RL 后训练链路是什么样的？ |

### 横向对比

| 文档 | 回答的问题 |
| :-- | :-- |
| **[调度与 KV 缓存](docs/06-scheduler-and-kv-cache.md)** | 三个推理引擎到底差在哪？ |
| **[一步 RL 与权重同步](docs/07-rl-step-and-weight-sync.md)** | 数据和权重怎么流动？旧 KV 怎么处理？ |

> [!TIP]
> **想懂推理**：vLLM，SGLang，TensorRT-LLM，再看调度对比。\
> **想懂 RL 后训练**：slime，一步 RL，verl，遇到训练细节再看 Megatron-LM。

## 几个值得记住的结论

1. **vLLM 的调度器没有 prefill 和 decode 的概念**，只有“这个请求还差多少 token 没算”。分块和抢占都由此自然得出。
2. **三个推理引擎对“输出会多长”的态度不同。** vLLM 不预留，不够再抢占；SGLang 按一个会自我修正的比例预留；TensorRT-LLM 可以选全额预留或完全不留。

   <p align="center">
     <picture>
       <source media="(prefers-color-scheme: dark)" srcset="docs/images/trtllm-capacity-dark.svg">
       <img alt="两种容量策略：MAX_UTILIZATION 只占用已经写入的 KV，GUARANTEED_NO_EVICT 按最长输出预留" src="docs/images/trtllm-capacity-light.svg">
     </picture>
   </p>

3. **CPU 与 GPU 重叠用的是同一个技巧**：下一步只需要知道“会有一个 token”，不需要知道它的值。

   <p align="center">
     <picture>
       <source media="(prefers-color-scheme: dark)" srcset="docs/images/sglang-overlap-dark.svg">
       <img alt="普通循环中 GPU 会等待 CPU；重叠循环中 CPU 在 GPU 计算时完成上一批收尾和下一批调度" src="docs/images/sglang-overlap-light.svg">
     </picture>
   </p>

4. **换权重时最难的是旧 KV，不是传输。** 暂停的几种模式，区别就在于旧 KV 留不留、由谁来续写。
5. **共卡 RL 的时序由显存决定**：先恢复推理权重，同步完，最后才分配 KV。

   <p align="center">
     <picture>
       <source media="(prefers-color-scheme: dark)" srcset="docs/images/gpu-memory-dark.svg">
       <img alt="训推共卡时，推理权重、KV、训练权重、优化器状态在各阶段是否占用显存" src="docs/images/gpu-memory-light.svg">
     </picture>
   </p>

## 看图说明

全部配图用同一套颜色，并会跟随 GitHub 的浅色或深色主题切换。

| 颜色 | 含义 |
| :-- | :-- |
| 🟦 蓝 | 推理 |
| 🟧 橙 | 训练 |
| 🟩 绿 | 数据和缓存 |
| 🟪 紫 | 控制和调度 |

图由 [`tools/diagrams.py`](tools/diagrams.py) 生成，改图只需改脚本，再运行 `python3 tools/diagrams.py`。

## 分析的版本

| 框架 | commit | 日期 |
| :-- | :-- | :-- |
| [vLLM](https://github.com/vllm-project/vllm) | `2bd4b40edc0d` | 2027-01-01 |
| [SGLang](https://github.com/sgl-project/sglang) | `d701c8d986b9` | 2027-01-01 |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | `4d56ff64f9b9` | 2027-01-01 |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | `ff7fe98d1575` | 2027-01-01 |
| [verl](https://github.com/verl-project/verl) | `5444681aca83` | 2026-12-31 |
| [slime](https://github.com/THUDM/slime) | `d07f0eb18a95` | 2026-12-29 |

> [!WARNING]
> 这些是各自主干当时的最新提交，**不是一套互相兼容的组合**。slime 和 verl 各自要求特定版本的推理引擎和 Megatron，要实际运行请以它们的安装说明为准。

## 范围和局限

- 只覆盖主流程。每篇文末列出了没有读的部分。
- 这些项目变化很快，行号和类名会过时，所以链接固定在上面的 commit。

<details>
<summary><b>校验和更新链接</b></summary>

所有源码链接的行号由脚本解析得到，不是手写的。

```bash
tools/fetch_sources.sh          # 拉取固定版本的源码到 ./sources
python3 tools/links.py check    # 核对每个链接的符号和行号
```

升级版本时，改 `tools/sources.json` 里的 commit，重新拉取，再运行 `python3 tools/links.py relink`。脚本会更新行号，并列出已经移动或消失的符号，这些就是正文需要重写的地方。

</details>

## 相关项目

[prefix-cache-replay](https://github.com/yinxueyin-ai/prefix-cache-replay)：在 CPU 上用 SGLang 和 vLLM 的真实前缀缓存代码重放公开请求轨迹。
