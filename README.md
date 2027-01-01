# 大模型训练与推理框架源码梳理

梳理 Megatron-LM、vLLM、SGLang、verl、slime 的运行流程、核心模块的设计和实现。每个结论都链接到固定 commit 的源码，可以点进去核对。

## 五个框架是什么关系

```mermaid
flowchart TB
    subgraph RL[RL 后训练框架: 编排生成和训练]
        slime
        verl
    end
    subgraph T[训练]
        M[Megatron-LM]
        F[FSDP 等]
    end
    subgraph I[推理]
        V[vLLM]
        S[SGLang]
    end
    slime --> M
    slime --> S
    verl --> M
    verl --> F
    verl --> V
    verl --> S
```

## 目录

| 文档 | 回答的问题 |
| --- | --- |
| [01 Megatron-LM](docs/01-megatron.md) | 模型怎么切到多张卡？通信怎么藏到计算后面？ |
| [02 vLLM](docs/02-vllm.md) | 一个 token 预算怎么统一 prefill、decode 和抢占？ |
| [03 SGLang](docs/03-sglang.md) | 前缀复用怎么影响调度和准入？ |
| [04 verl](docs/04-verl.md) | 怎么用一个驱动进程指挥很多 GPU？后端怎么做到可换？ |
| [05 slime](docs/05-slime.md) | 最短的 RL 后训练链路是什么样的？ |
| [06 对比：调度与 KV 缓存](docs/06-scheduler-and-kv-cache.md) | vLLM 和 SGLang 到底差在哪？ |
| [07 对比：一步 RL 与权重同步](docs/07-rl-step-and-weight-sync.md) | 数据和权重怎么流动？旧 KV 怎么处理？ |

建议的顺序：

- **想懂推理**：02 → 03 → 06。
- **想懂 RL 后训练**：05 → 07 → 04，遇到训练细节再看 01。

## 几个值得记住的结论

1. **vLLM 的调度器没有 prefill 和 decode 的概念**，只有“这个请求还差多少 token 没算”。分块和抢占都由此自然得出。
2. **两个推理引擎对“输出会多长”的态度相反。** vLLM 不预留，不够再抢占；SGLang 按一个会自我修正的比例预留。
3. **两边的 CPU 与 GPU 重叠是同一个技巧**：下一步只需要知道“会有一个 token”，不需要知道它的值。
4. **换权重时最难的是旧 KV，不是传输。** 暂停的几种模式，区别就在于旧 KV 留不留、由谁来续写。
5. **共卡 RL 的时序由显存决定**：先恢复推理权重，同步完，最后才分配 KV。

## 分析的版本

| 框架 | commit | 日期 |
| --- | --- | --- |
| [SGLang](https://github.com/sgl-project/sglang) | `d701c8d986b9` | 2027-01-01 |
| [vLLM](https://github.com/vllm-project/vllm) | `2bd4b40edc0d` | 2027-01-01 |
| [verl](https://github.com/verl-project/verl) | `5444681aca83` | 2026-12-31 |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | `ff7fe98d1575` | 2027-01-01 |
| [slime](https://github.com/THUDM/slime) | `d07f0eb18a95` | 2026-12-29 |

这些是各自主干当时的最新提交，**不是一套互相兼容的组合**。slime 和 verl 各自要求特定版本的推理引擎和 Megatron，要实际运行请以它们的安装说明为准。

## 范围和局限

- 内容来自**阅读源码，没有在 GPU 上运行过**，所以没有性能数字。关于性能的说法是从代码逻辑推断的。
- 只覆盖主流程。每篇文末列出了没有读的部分。
- 这些项目变化很快，行号和类名会过时，所以链接固定在上面的 commit。

## 校验和更新链接

所有源码链接的行号由脚本解析得到，不是手写的。

```bash
tools/fetch_sources.sh          # 拉取固定版本的源码到 ./sources
python3 tools/links.py check    # 核对每个链接的符号和行号
```

升级版本时，改 `tools/sources.json` 里的 commit，重新拉取，再运行 `python3 tools/links.py relink`。脚本会更新行号，并列出已经移动或消失的符号，这些就是正文需要重写的地方。

## 相关项目

[prefix-cache-replay](https://github.com/yinxueyin-ai/prefix-cache-replay)：在 CPU 上用 SGLang 和 vLLM 的真实前缀缓存代码重放公开请求轨迹。
