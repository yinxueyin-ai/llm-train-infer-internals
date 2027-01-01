#!/usr/bin/env python3
"""生成 docs/images/ 下的全部配图，每张浅色、深色各一份。只用标准库。

  python3 tools/diagrams.py

颜色代表角色，全仓库统一：蓝 = 推理，橙 = 训练，绿 = 数据与缓存，紫 = 控制与调度，灰 = 其他。
文字放不进方框时会直接报错，不会生成溢出的图。
"""
import pathlib
import unicodedata
from html import escape

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs/images"
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei','Noto Sans CJK SC','WenQuanYi Zen Hei',sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'PingFang SC','Microsoft YaHei','Noto Sans CJK SC','WenQuanYi Zen Hei',monospace"

# 每个角色: (填充, 描边, 文字)
THEMES = {
    "light": {
        "bg": "#ffffff", "frame": "#d8dee6", "text": "#1f2733", "muted": "#5b6675", "line": "#7b8794", "grid": "#e6eaef",
        "infer": ("#e8f1fd", "#3b82d6", "#164a86"), "train": ("#fdf0e1", "#d9822b", "#874508"),
        "data": ("#e3f5ee", "#2a9d78", "#0f5c44"), "ctrl": ("#f0ebfc", "#7c5cd0", "#49308f"),
        "gray": ("#f3f5f8", "#94a0ae", "#3a4552"),
    },
    "dark": {
        "bg": "#0d1117", "frame": "#30363d", "text": "#e6edf3", "muted": "#9aa6b2", "line": "#7d8896", "grid": "#21262d",
        "infer": ("#12263d", "#4c94e6", "#b5d6fb"), "train": ("#33220f", "#dd8f3e", "#f8d2a5"),
        "data": ("#0f2d25", "#38b28b", "#a9e6d1"), "ctrl": ("#241c3d", "#9479e0", "#d5c8fb"),
        "gray": ("#1b2129", "#6b7683", "#ccd5df"),
    },
}


def width(s, size, mono=False):
    per = {True: 0.61, False: 0.56}[mono]
    return sum(size if unicodedata.east_asian_width(c) in "WF" else size * per for c in s)


class Fig:
    """坐标手工给定，颜色延迟到输出时按主题代入。"""

    def __init__(self, name, w, h, alt):
        self.name, self.w, self.h, self.alt, self.body = name, w, h, alt, []
        FIGS.append(self)

    def add(self, s):
        self.body.append(s)

    def text(self, x, y, s, size=13, color="text", anchor="middle", weight=400, mono=False):
        family = MONO if mono else SANS
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{{{color}}}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" font-family="{family}">{escape(s).replace("{", "(").replace("}", ")")}</text>')

    def box(self, x, y, w, h, title, sub=(), c="gray", mono=False, dash=False, size=14.5, rx=9):
        sub = [sub] if isinstance(sub, str) else list(sub)
        for s, sz, m in [(title, size, mono)] + [(s, 12, False) for s in sub]:
            if width(s, sz, m) > w - 10:
                raise ValueError(f"{self.name}: “{s}” 宽 {width(s, sz, m):.0f}，方框只有 {w}")
        d = ' stroke-dasharray="5 4"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{{{c}.0}}" stroke="{{{c}.1}}" stroke-width="1.4"{d}/>')
        top = y + h / 2 - (len(sub) * 18) / 2 + size * 0.35
        self.text(x + w / 2, round(top, 1), title, size, c + ".2", weight=600, mono=mono)
        for i, s in enumerate(sub):
            self.text(x + w / 2, round(top + 19 + i * 18, 1), s, 12, "muted")

    def group(self, x, y, w, h, label, c="gray"):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="13" fill="{{{c}.0}}" fill-opacity=".38" '
                 f'stroke="{{{c}.1}}" stroke-opacity=".55" stroke-width="1.1"/>')
        self.text(x + 15, y + 23, label, 13, c + ".2", "start", 600)

    def arrow(self, *pts, label=None, at=None, c="line", dash=False, both=False, anchor="middle"):
        """折线箭头，拐角为圆角。label 的位置默认取最长一段的中点。"""
        d = f"M{pts[0][0]} {pts[0][1]}"
        for a, b, n in zip(pts, pts[1:], pts[2:]):
            r = min(9, *(max(abs(p[0] - q[0]), abs(p[1] - q[1])) / 2 for p, q in ((a, b), (b, n))))
            ux, uy = [(v > 0) - (v < 0) for v in (b[0] - a[0], b[1] - a[1])]
            vx, vy = [(v > 0) - (v < 0) for v in (n[0] - b[0], n[1] - b[1])]
            d += f"L{b[0] - ux * r} {b[1] - uy * r}Q{b[0]} {b[1]} {b[0] + vx * r} {b[1] + vy * r}"
        d += f"L{pts[-1][0]} {pts[-1][1]}"
        key = c.split(".")[0]
        color = "{line}" if c == "line" else f"{{{c}.1}}"
        extra = (' stroke-dasharray="5 4"' if dash else "") + (f' marker-start="url(#a-{key})"' if both else "")
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.7"{extra} marker-end="url(#a-{key})"/>')
        if label:
            if at is None:
                a, b = max(zip(pts, pts[1:]), key=lambda s: abs(s[0][0] - s[1][0]) + abs(s[0][1] - s[1][1]))
                at = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            self.tag(at[0], at[1], label, "muted" if c == "line" else c + ".2")

    def tag(self, x, y, s, color="muted"):
        w = width(s, 12) + 12
        self.add(f'<rect x="{x - w / 2:.1f}" y="{y - 10}" width="{w:.1f}" height="20" rx="5" fill="{{bg}}"/>')
        self.text(x, y + 4.3, s, 12, color)

    def badge(self, x, y, n, c="ctrl"):
        self.add(f'<circle cx="{x}" cy="{y}" r="11" fill="{{{c}.1}}"/>')
        self.text(x, y + 4.3, str(n), 12, "bg", weight=700)

    def line(self, x1, y1, x2, y2, c="grid", dash=False, w=1.2):
        d = ' stroke-dasharray="4 4"' if dash else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{{{c}}}" stroke-width="{w}"{d}/>')

    def sequence(self, actors, steps, top=24, gap=46):
        """actors: [(x, 标题, 颜色)]；steps: (从, 到, 文字[, 颜色[, 虚线]]) 或 ("frame", 步数, 文字)。"""
        end = top + 44 + gap * (sum(s[0] != "frame" for s in steps) + 0.55)
        for x, title, c in actors:
            self.line(x, top + 40, x, end, "line", True)
            w = width(title, 14.5) + 34
            self.box(x - w / 2, top, w, 40, title, c=c)
        y, n = top + 44, 0
        for s in steps:
            if s[0] == "frame":
                x0, x1 = actors[0][0] - 62, actors[-1][0] + 62
                self.add(f'<rect x="{x0}" y="{y + 12}" width="{x1 - x0}" height="{gap * s[1] + 2}" rx="9" fill="{{gray.0}}" '
                         f'fill-opacity=".55" stroke="{{gray.1}}" stroke-dasharray="4 4" stroke-opacity=".7"/>')
                self.text(actors[0][0] + 12, y + 29, s[2], 12, "muted", "start", 600)
                continue
            y, n = y + gap, n + 1
            a, b, label = actors[s[0]][0], actors[s[1]][0], s[2]
            c, dash = (s[3] if len(s) > 3 else "ctrl"), (s[4] if len(s) > 4 else False)
            if a == b:
                self.arrow((a, y - 9), (a + 32, y - 9), (a + 32, y + 9), (a + 3, y + 9), c=c)
                self.text(a + 42, y + 4, label, 12.5, "text", "start")
            else:
                self.arrow((a, y), (b + (-3 if b > a else 3), y), c=c, dash=dash)
                self.tag((a + b) / 2, y - 12, label, "text")
            self.badge(min(x for x, *_ in actors) - 84, y, n, "gray")
        if end + 8 > self.h:
            raise ValueError(f"{self.name}: 时序图高 {end + 8}，画布 {self.h}")

    def render(self, theme):
        t = THEMES[theme]
        flat = {k: v for k, v in t.items() if isinstance(v, str)}
        flat |= {f"{k}.{i}": c for k, v in t.items() if isinstance(v, tuple) for i, c in enumerate(v)}
        marks = "".join(
            f'<marker id="a-{k}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M0 .8L9.5 5L0 9.2z" fill="{t[k] if k == "line" else t[k][1]}"/></marker>'
            for k in ("line", "infer", "train", "data", "ctrl", "gray"))
        body = "\n".join(self.body)
        for k, v in flat.items():
            body = body.replace("{" + k + "}", v)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img">\n'
                f'<title>{escape(self.alt)}</title><defs>{marks}</defs>\n'
                f'<rect x=".75" y=".75" width="{self.w - 1.5}" height="{self.h - 1.5}" rx="14" fill="{t["bg"]}" stroke="{t["frame"]}"/>\n{body}\n</svg>\n')


FIGS = []


def overview():
    f = Fig("overview", 960, 430, "六个框架的关系：verl 可对接多种训练和推理后端，slime 固定使用 Megatron-LM 和 SGLang")
    f.box(30, 28, 900, 64, "verl", "RL 后训练框架：训练和推理后端都可以换", "ctrl", size=18)
    f.group(30, 142, 330, 140, "训练", "train")
    f.group(440, 142, 490, 140, "推理", "infer")
    f.box(46, 180, 142, 82, "FSDP 等", ["其他训练后端"], "gray", size=16)
    f.box(202, 180, 142, 82, "Megatron-LM", ["大规模并行训练"], "train", size=16)
    f.box(456, 180, 144, 82, "SGLang", ["前缀复用优先"], "infer", size=16)
    f.box(613, 180, 144, 82, "vLLM", ["统一 token 预算"], "infer", size=16)
    f.box(770, 180, 144, 82, "TensorRT-LLM", ["NVIDIA 官方引擎"], "infer", size=16)
    f.box(30, 338, 900, 64, "slime", "RL 后训练框架：固定用 Megatron-LM 和 SGLang，代码最短", "ctrl", size=18)
    for x in (117, 273, 528, 685, 842):
        f.arrow((x, 92), (x, 177), c="ctrl")
    for x in (273, 528):
        f.arrow((x, 338), (x, 265), c="ctrl")
    f.arrow((360, 200), (437, 200), c="train")
    f.text(399, 191, "新权重", 12, "train.2")
    f.arrow((440, 242), (363, 242), c="infer")
    f.text(401, 261, "样本", 12, "infer.2")


def megatron_step():
    f = Fig("megatron-step", 960, 340, "Megatron 一步训练：初始化后循环执行清梯度、前向反向、梯度收尾、优化器更新、日志存档")
    f.box(40, 30, 190, 66, "pretrain", "入口", "gray", mono=True)
    f.box(290, 30, 250, 66, "initialize_megatron", "建立各维度的进程组", "ctrl", mono=True)
    f.box(600, 30, 320, 66, "setup_model_and_optimizer", "建模型，包上精度转换和 DDP，建优化器", "ctrl", mono=True)
    f.arrow((230, 63), (287, 63))
    f.arrow((540, 63), (597, 63))
    f.group(40, 140, 880, 172, "训练循环 train", "train")
    cells = [("清空梯度", "连续梯度缓冲区归零"), ("前向和反向", "多个 micro-batch 累加"), ("梯度收尾", "等待同步，统一缩放"),
             ("优化器更新", "检查溢出，裁剪，更新"), ("日志与存档", "学习率调度")]
    for i, (a, b) in enumerate(cells):
        x = 60 + i * 172
        f.box(x, 182, 152, 68, a, b, "train" if i < 4 else "gray")
        if i:
            f.arrow((x - 20, 216), (x - 3, 216))
    f.arrow((760, 96), (760, 118), (195, 118), (195, 179))
    f.arrow((824, 250), (824, 284), (136, 284), (136, 253), label="下一步", at=(480, 284))


def simulate_1f1b(stages, mbs):
    """按 schedules.py 的顺序（预热、1F1B、收尾）和跨段依赖，推出每个操作的时刻。"""
    order = []
    for r in range(stages):
        warm = min(stages - r - 1, mbs)
        ops = [("F", m) for m in range(warm)]
        for k in range(mbs - warm):
            ops += [("F", warm + k), ("B", k)]
        order.append(ops + [("B", m) for m in range(mbs - warm, mbs)])
    done, t = {}, 0
    while any(order):
        now = []
        for r, ops in enumerate(order):
            if not ops:
                continue
            kind, m = ops[0]
            need = ("F", r - 1, m) if kind == "F" and r else ("B", r + 1, m) if kind == "B" and r < stages - 1 else None
            if need is None or done.get(need, t) < t:
                now.append((kind, r, m))
                ops.pop(0)
        for op in now:
            done[op] = t
        t += 1
    return done, t


def megatron_1f1b():
    done, total = simulate_1f1b(4, 6)
    cw, x0, y0 = 42, 110, 66
    f = Fig("megatron-1f1b", 960, 320, "1F1B 流水线时间表：4 段、6 个 micro-batch，先预热前向，再一前一反，最后收尾反向")
    scale = min(cw, (930 - x0) / total)
    f.text(30, 36, "1F1B 时间表：4 段流水线，6 个 micro-batch", 14.5, "text", "start", 600)
    for r in range(4):
        y = y0 + r * 50
        f.text(30, y + 25, f"第 {r} 段", 13, "muted", "start")
        f.add(f'<rect x="{x0}" y="{y}" width="{scale * total:.1f}" height="40" rx="7" fill="{{grid}}" fill-opacity=".55"/>')
    for (kind, r, m), t in done.items():
        f.box(round(x0 + t * scale + 1.5, 1), y0 + r * 50 + 2, round(scale - 3, 1), 36, f"{kind}{m + 1}",
              c="infer" if kind == "F" else "train", size=13, rx=6)
    f.arrow((x0, 276), (x0 + scale * total, 276))
    f.text(x0 + scale * total, 298, "时间", 12, "muted", "end")
    f.box(x0, 286, 22, 18, "F", c="infer", size=11, rx=4)
    f.text(x0 + 30, 299, "前向", 12, "muted", "start")
    f.box(x0 + 80, 286, 22, 18, "B", c="train", size=11, rx=4)
    f.text(x0 + 110, 299, "反向", 12, "muted", "start")
    f.text(x0 + 165, 299, "空白是流水线气泡。假设前向和反向耗时相同。", 12, "muted", "start")


def megatron_optimizer():
    f = Fig("megatron-optimizer", 960, 290, "分布式优化器：梯度 reduce-scatter 后每个 rank 只更新自己的一段，再 all-gather 参数")
    heads = [(130, "完整的本地梯度"), (385, "自己负责的一段"), (610, "只更新这一段"), (838, "完整的新参数")]
    for x, s in heads:
        f.text(x, 36, s, 13.5, "text", weight=600)
    for r in range(2):
        y = 62 + r * 104
        f.text(28, y + 34, f"DP {r}", 13, "muted", "start", 600)
        for i in range(2):
            f.box(75 + i * 58, y + 8, 54, 42, "梯度" + "AB"[i], c="train", size=13, rx=6)
            f.box(781 + i * 58, y + 8, 54, 42, "参数" + "AB"[i], c="infer", size=13, rx=6)
        f.box(348, y + 8, 74, 42, "梯度" + "AB"[r], c="train", size=13, rx=6)
        f.box(545, y + 8, 130, 42, f"参数{'AB'[r]} + 动量{'AB'[r]}", c="ctrl", size=13, rx=6)
        f.arrow((422, y + 29), (542, y + 29))
    for x, s in ((267, "reduce-scatter"), (728, "all-gather")):
        f.add(f'<rect x="{x - 15}" y="62" width="30" height="162" rx="8" fill="{{data.0}}" stroke="{{data.1}}" stroke-width="1.3"/>')
        f.add(f'<text transform="translate({x + 4.5} 143) rotate(-90)" font-size="13" fill="{{data.2}}" text-anchor="middle" font-weight="600" font-family="{SANS}">{s}</text>')
        left, right = (190, 345) if x < 500 else (675, 778)
        for y in (91, 195):
            f.arrow((left, y), (x - 18, y))
            f.arrow((x + 15, y), (right, y))
    f.text(480, 262, "优化器状态按 DP 数平分，所以每张卡只存自己那一段的动量。", 12.5, "muted")


def vllm_process():
    f = Fig("vllm-process", 960, 300, "vLLM 进程结构：前端进程、EngineCore 进程、每张卡一个 Worker 进程")
    f.group(30, 34, 250, 232, "前端进程", "gray")
    f.box(50, 74, 210, 64, "HTTP 服务", "接收请求，流式返回", "gray")
    f.box(50, 178, 210, 68, "AsyncLLM", "分词，反分词，停止词", "gray", mono=True)
    f.arrow((155, 138), (155, 175), both=True)
    f.group(365, 34, 250, 232, "EngineCore 进程", "ctrl")
    f.box(385, 74, 210, 64, "run_busy_loop", "调度器，KV 管理", "ctrl", mono=True)
    f.box(385, 178, 210, 68, "收发线程", "输入队列，输出队列", "ctrl")
    f.arrow((490, 138), (490, 175), both=True)
    f.group(710, 34, 220, 232, "每张卡一个 Worker 进程", "infer")
    for i in (2, 1):
        f.box(734 + i * 7, 74 + i * 7, 158, 150, "", c="infer")
    f.box(734, 74, 158, 150, "GPUModelRunner", ["前向", "采样"], "infer", mono=True)
    f.arrow((260, 212), (382, 212), label="ZMQ", at=(322, 212), both=True)
    f.arrow((595, 106), (731, 106), both=True)
    f.tag(663, 86, "共享内存")


def vllm_step():
    f = Fig("vllm-step", 960, 400, "vLLM EngineCore.step 的时序")
    f.sequence([(150, "Scheduler", "ctrl"), (470, "EngineCore", "gray"), (800, "Worker", "infer")], [
        (1, 0, "schedule()"),
        (0, 1, "每个请求这一步算几个 token", "ctrl", True),
        (1, 2, "execute_model，不阻塞", "infer"),
        (1, 0, "趁 GPU 在算，准备语法约束掩码"),
        (1, 2, "sample_tokens", "infer"),
        (2, 1, "采样出的 token", "infer", True),
        (1, 0, "更新：追加 token，判断停止，释放 KV"),
    ], gap=42)


def sglang_process():
    f = Fig("sglang-process", 960, 310, "SGLang 进程结构：TokenizerManager、Scheduler、Detokenizer 组成一个环")
    f.group(30, 34, 230, 166, "主进程", "gray")
    f.box(48, 72, 194, 42, "HTTP 服务", c="gray")
    f.box(48, 128, 194, 56, "TokenizerManager", "分词，请求状态", "gray", mono=True)
    f.group(350, 34, 300, 166, "Scheduler 进程，每个 rank 一个", "infer")
    f.box(368, 72, 264, 42, "事件循环", c="ctrl")
    f.box(368, 128, 126, 56, "Radix 缓存", "前缀复用", "data")
    f.box(506, 128, 126, 56, "ModelRunner", "前向，采样", "infer", mono=True)
    f.group(740, 34, 190, 166, "Detokenizer 进程", "gray")
    f.box(758, 90, 154, 72, "增量反分词", "token 变文字", "gray")
    f.arrow((260, 118), (347, 118), c="ctrl")
    f.tag(304, 98, "token")
    f.arrow((650, 118), (737, 118), c="ctrl")
    f.tag(694, 98, "新 token")
    f.arrow((835, 200), (835, 258), (145, 258), (145, 203), c="ctrl", label="文字流式返回", at=(490, 258))
    f.text(490, 288, "进程之间都用 ZMQ 通信", 12, "muted")


def sglang_overlap():
    f = Fig("sglang-overlap", 960, 372, "普通循环中 GPU 会等待 CPU；重叠循环中 CPU 在 GPU 计算时完成上一批收尾和下一批调度")

    def lanes(y, title):
        f.text(30, y - 14, title, 14.5, "text", "start", 600)
        for i, s in enumerate(("CPU", "GPU")):
            f.text(30, y + 25 + i * 48, s, 13, "muted", "start", 600)
            f.add(f'<rect x="80" y="{y + i * 48}" width="850" height="40" rx="7" fill="{{grid}}" fill-opacity=".55"/>')

    lanes(52, "普通循环：GPU 等 CPU")
    x = 82
    for i in range(1, 4):
        f.box(x, 54, 76, 36, f"组批 {i}", c="ctrl", size=12.5, rx=6)
        f.box(x + 78, 102, 126, 36, f"前向 {i}", c="infer", size=12.5, rx=6)
        f.box(x + 206, 54, 74, 36, f"收尾 {i}", c="data", size=12.5, rx=6)
        x += 282
    lanes(208, "重叠循环：CPU 的工作藏在 GPU 计算时间里")
    f.box(82, 210, 76, 36, "组批 1", c="ctrl", size=12.5, rx=6)
    x = 160
    for i in range(1, 7):
        f.box(x, 258, 124, 36, f"前向 {i}", c="infer", size=12.5, rx=6)
        if i < 6:
            if i > 1:
                f.box(x + 2, 210, 54, 36, f"收尾{i - 1}", c="data", size=12, rx=6)
            f.box(x + 58, 210, 62, 36, f"组批 {i + 1}", c="ctrl", size=12, rx=6)
        x += 127
    f.text(480, 326, "组批 2 时，批次 1 的 token 还没算出来。下一批只记录“去 GPU 的哪个位置取”，所以不用等。", 12.5, "muted")
    f.text(480, 348, "示意图，长度不代表实测时间。", 12, "muted")


def verl_arch():
    f = Fig("verl-arch", 960, 470, "verl 总体结构：驱动进程只传元数据，张量都放在 TransferQueue")
    f.group(290, 26, 380, 104, "驱动进程", "ctrl")
    f.box(330, 58, 300, 58, "PPOTrainer", "只拿到 KVBatchMeta，不碰张量", "ctrl", mono=True)
    f.box(40, 196, 250, 84, "AgentLoopWorker", ["多轮对话，调工具，算奖励"], "gray", mono=True)
    f.box(370, 196, 220, 84, "TransferQueue", ["存放所有张量"], "data", mono=True)
    f.box(670, 196, 250, 84, "GPU worker 组", ["BaseEngine：FSDP，Megatron 等"], "train")
    f.box(40, 360, 250, 78, "推理副本", ["vLLM，SGLang，TensorRT-LLM"], "infer")
    f.arrow((290, 87), (165, 87), (165, 193), label="派发 prompt", at=(165, 140), c="ctrl")
    f.arrow((670, 87), (795, 87), (795, 193), label="只下发 key", at=(795, 140), c="ctrl")
    f.arrow((290, 238), (367, 238), c="data")
    f.tag(329, 218, "写轨迹")
    f.arrow((590, 238), (667, 238), c="data", both=True)
    f.tag(629, 218, "按 key 取")
    f.arrow((165, 280), (165, 357), c="infer", both=True, label="token 进，token 出", at=(165, 319))
    f.arrow((795, 280), (795, 399), (293, 399), c="train", label="checkpoint engine 同步新权重", at=(545, 399))


def verl_step():
    f = Fig("verl-step", 960, 330, "verl 一步 PPO：取样本、算 log prob、参考 log prob、价值、优势、更新 critic、更新 actor、同步权重")
    rows = [
        [("取一批轨迹", "来自回放区", "data", 0), ("奖励模型打分", "可选", "gray", 1), ("重算 log prob", "用当前 actor", "train", 0), ("参考 log prob", "可选", "gray", 1)],
        [("同步权重", "on_step_end", "infer", 0), ("更新 actor", "过了 critic 预热期", "train", 0), ("更新 critic", "可选", "gray", 1), ("算价值和优势", "价值可选", "ctrl", 0)],
    ]
    for r, row in enumerate(rows):
        for i, (a, b, c, d) in enumerate(row):
            x, y = 50 + i * 225, 42 + r * 148
            f.box(x, y, 185, 72, a, b, c, dash=bool(d))
            n = i + 1 if r == 0 else 8 - i
            f.badge(x + 2, y + 2, n, c)
            if i:
                f.arrow(*(((x - 40, y + 36), (x - 3, y + 36)) if r == 0 else ((x, y + 36), (x - 37, y + 36))))
    f.arrow((817, 114), (817, 187))
    f.arrow((142, 190), (142, 117), label="下一步")
    f.text(480, 298, "每一步都一样：驱动进程发 key，worker 从 TransferQueue 取张量，算完写回新字段。虚线框是可选步骤。", 12.5, "muted")


def verl_sync():
    f = Fig("verl-sync", 960, 366, "verl 分离部署时的权重同步时序")
    f.sequence([(150, "训练 worker", "train"), (470, "同步管理者", "ctrl"), (800, "推理副本", "infer")], [
        (1, 2, "中止请求，释放 KV"),
        (1, 0, "建立传输组"),
        (1, 2, "建立传输组"),
        (0, 2, "发送新权重", "train"),
        (1, 2, "恢复 KV"),
        (1, 2, "恢复生成"),
    ], gap=43)


def slime_loop():
    f = Fig("slime-loop", 960, 372, "slime 主循环：生成、让出显存、训练、存档、恢复推理权重、同步、恢复 KV")
    f.box(40, 30, 250, 62, "启动时先同步一次权重", "保证两边模型一致", "ctrl")
    top = [("生成一批样本", "带奖励", "infer", 0), ("推理让出显存", "可选", "infer", 1), ("训练 critic", "可选，价值传给 actor", "train", 1), ("训练 actor", "", "train", 0)]
    bot = [("恢复 KV 显存", "可选", "infer", 1), ("同步权重", "期间暂停准入", "ctrl", 0), ("恢复推理权重显存", "可选", "infer", 1), ("存档，让出显存", "按配置执行", "train", 1)]
    for r, row in enumerate((top, bot)):
        for i, (a, b, c, d) in enumerate(row):
            x, y = 40 + i * 230, 138 + r * 118
            f.box(x, y, 190, 66, a, b or (), c, dash=bool(d))
            if i:
                f.arrow(*(((x - 40, y + 33), (x - 3, y + 33)) if r == 0 else ((x, y + 33), (x - 37, y + 33))))
    f.arrow((135, 92), (135, 135))
    f.arrow((825, 204), (825, 253))
    f.arrow((135, 256), (135, 207), label="下一轮")
    f.text(480, 350, "虚线框取决于配置。训推共卡时，靠“让出”和“恢复”错开显存。", 12.5, "muted")


def slime_sync():
    f = Fig("slime-sync", 960, 410, "slime 分开部署时的权重同步时序")
    f.sequence([(150, "训练侧 rank 0", "train"), (450, "每个 PP 段的发送 rank", "train"), (800, "SGLang 引擎", "infer")], [
        (0, 2, "暂停生成：abort 或 in_place"),
        (0, 2, "清 KV 缓存（本次需要时）"),
        ("frame", 3, "逐桶：先普通参数，再专家参数"),
        (1, 1, "收齐 TP 切片，转成 HF 格式", "train"),
        (1, 2, "元数据走 Ray", "data"),
        (1, 2, "张量走 NCCL 广播", "train"),
        (0, 2, "继续生成"),
    ], gap=44)


def rl_step():
    f = Fig("rl-step", 960, 290, "一步 RL：生成、算奖励、组 batch、算优势、训练，新权重回到推理引擎")
    f.group(30, 40, 200, 150, "推理", "infer")
    f.box(48, 82, 164, 88, "生成回答", ["vLLM，SGLang", "输出 token 和 log prob"], "infer")
    f.box(282, 92, 130, 68, "算奖励", "规则或模型", "gray")
    f.box(464, 92, 130, 68, "组 batch", "归一化奖励", "data")
    f.group(646, 40, 284, 150, "训练", "train")
    f.box(662, 82, 118, 88, "算优势", ["重算 log prob"], "train")
    f.box(800, 82, 118, 88, "更新模型", ["Megatron", "FSDP"], "train")
    for a, b in ((212, 279), (412, 461), (594, 659), (780, 797)):
        f.arrow((a, 126), (b, 126))
    f.arrow((859, 170), (859, 238), (130, 238), (130, 173), c="train", label="权重同步：先处理旧 KV，再传新权重", at=(495, 238))


def gpu_memory():
    f = Fig("gpu-memory", 960, 350, "训推共卡时，推理权重、KV、训练权重、优化器状态在各阶段是否占用显存")
    cols = ["生成", "训练", "恢复推理权重", "同步权重", "恢复 KV，再生成"]
    rows = [("推理权重", "infer", [(0, 1), (2, 5)]), ("KV 缓存", "data", [(0, 1), (4, 5)]),
            ("训练权重", "train", [(1, 4)]), ("优化器状态", "ctrl", [(1, 2)])]
    x0, cw = 140, 158
    for i, s in enumerate(cols):
        f.badge(x0 + i * cw + 14, 38, i + 1, "gray")
        f.text(x0 + i * cw + 31, 42.5, s, 13, "text", "start", 600)
    for r, (name, c, spans) in enumerate(rows):
        y = 66 + r * 54
        f.text(30, y + 27, name, 13.5, "text", "start", 600)
        f.add(f'<rect x="{x0}" y="{y}" width="{cw * 5}" height="44" rx="8" fill="{{grid}}" fill-opacity=".5"/>')
        for a, b in spans:
            f.box(x0 + a * cw + 3, y + 3, (b - a) * cw - 6, 38, "占用", c=c, size=13, rx=7)
    for i in range(1, 5):
        f.line(x0 + i * cw, 60, x0 + i * cw, 280, "line", True, 1)
    f.text(480, 308, "第 3、4 步两份权重同时在显存里，这时还不能分配 KV，所以 KV 留到最后恢复。", 12.5, "muted")
    f.text(480, 330, "示意图，实际执行哪些步骤取决于各框架的 offload 配置。", 12, "muted")


def scheduling():
    f = Fig("scheduling", 960, 452, "8000 token 的长 prompt 到来时，vLLM 每步混合 decode 和 prefill，SGLang 默认先把 prefill 跑完")
    x0, sw = 120, 132

    def row(y, title, note, steps):
        f.text(30, y, title, 15, "text", "start", 600)
        f.text(930, y, note, 12.5, "muted", "end")
        for i, parts in enumerate(steps):
            x = x0 + i * sw
            f.add(f'<rect x="{x}" y="{y + 16}" width="{sw - 10}" height="116" rx="8" fill="{{grid}}" fill-opacity=".55"/>')
            f.text(x + (sw - 10) / 2, y + 150, f"第 {i + 1} 步", 12, "muted")
            for top, h, label, c in parts:
                f.box(x + 3, y + 16 + top, sw - 16, h, label, c=c, size=12.5, rx=6)
        f.text(30, y + 79, "每步算什么", 12, "muted", "start")

    dec, pre = (3, 24, "30 个 decode", "infer"), lambda n: (30, 83, f"prefill {n}", "train")
    only = (88, 25, "30 个 decode", "infer")
    row(40, "vLLM", "每步都有输出，但每步变长", [[dec, pre(2018)], [dec, pre(2018)], [dec, pre(2018)], [dec, pre(1946)], [(3, 24, "31 个 decode", "infer")], [(3, 24, "31 个 decode", "infer")]])
    full = lambda n: [(3, 110, f"prefill {n}", "train")]
    row(238, "SGLang 默认", "长 prompt 先算完，其他请求停顿", [full(2048), full(2048), full(2048), full(1856), [(3, 24, "31 个 decode", "infer")], [(3, 24, "31 个 decode", "infer")]])
    f.text(480, 424, "假设 30 个请求在生成，来了一个 8000 token 的 prompt，每步预算 2048。按调度规则推算，不是实测。", 12.5, "muted")


def prefix_index():
    f = Fig("prefix-index", 960, 410, "同样三个请求的前缀，用链式哈希表和 radix 树的两种索引方式")
    f.group(24, 24, 448, 330, "vLLM：链式哈希表", "infer")
    f.text(44, 76, "块哈希 = hash(父块哈希, 本块 token)", 12.5, "muted", "start")
    rows = [("h1", "系统提示词", "—"), ("h2", "问题 A", "h1"), ("h3", "回答 A", "h2"), ("h4", "问题 B", "h1")]
    for x, s in ((90, "哈希"), (235, "KV 块"), (390, "父哈希")):
        f.text(x, 108, s, 12.5, "text", weight=600)
    for i, (h, v, p) in enumerate(rows):
        y = 120 + i * 50
        f.box(50, y, 80, 40, h, c="ctrl", mono=True, size=14)
        f.box(155, y, 160, 40, v, c="data", size=13.5)
        f.arrow((130, y + 20), (152, y + 20))
        f.text(390, y + 25, p, 13.5, "muted", mono=True)
    f.text(248, 340, "逐块查表，第一个没命中就停", 12.5, "text")
    f.group(488, 24, 448, 330, "SGLang：Radix 树", "infer")
    f.text(508, 76, "共享的前缀只存一次，结构直接可见", 12.5, "muted", "start")
    f.box(672, 92, 80, 34, "根", c="gray")
    f.box(622, 154, 180, 40, "系统提示词", c="data", size=13.5)
    f.box(522, 228, 160, 40, "问题 A", c="data", size=13.5)
    f.box(742, 228, 160, 40, "问题 B", c="data", size=13.5)
    f.box(522, 286, 160, 34, "回答 A", c="data", size=13.5)
    f.arrow((712, 126), (712, 151))
    f.arrow((682, 194), (682, 211), (602, 211), (602, 225))
    f.arrow((742, 194), (742, 211), (822, 211), (822, 225))
    f.arrow((602, 268), (602, 283))
    f.text(712, 340, "沿树往下走，只能从叶子开始淘汰", 12.5, "text")
    f.text(480, 384, "两种结构保存的 KV 完全相同，差别在于能不能直接看出哪些请求共享前缀。", 12.5, "muted")


def trtllm_process():
    f = Fig("trtllm-process", 960, 330, "TensorRT-LLM 进程结构：前端进程经 ZMQ 把请求发给 rank 0，rank 0 广播给其他 rank，每个 rank 各自调度和前向")
    f.group(30, 34, 250, 262, "前端进程", "gray")
    f.box(50, 78, 210, 72, "LLM / AsyncLLM", "分词，反分词，HTTP 服务", "gray")
    f.box(50, 200, 210, 72, "Executor 代理", "MPI（默认），RPC，Ray 三种", "gray")
    f.arrow((155, 150), (155, 197), both=True)
    f.group(375, 34, 320, 262, "rank 0 进程", "infer")
    f.box(395, 78, 280, 50, "Worker", "收请求，回结果", "gray", mono=True)
    f.box(395, 150, 280, 126, "", c="ctrl")
    f.text(535, 174, "PyExecutor 线程", 14.5, "ctrl.2", weight=600)
    for i, (a, c) in enumerate((("调度器", "ctrl"), ("KV 管理", "data"), ("前向", "infer"), ("采样", "infer"))):
        f.box(409 + (i % 2) * 130, 186 + (i // 2) * 42, 122, 36, a, c=c, size=13, rx=7)
    f.arrow((535, 128), (535, 147), both=True)
    f.group(770, 34, 160, 262, "其他 rank", "infer")
    for i in (2, 1):
        f.box(786 + i * 6, 150 + i * 6, 116, 104, "", c="ctrl")
    f.box(786, 150, 116, 104, "PyExecutor", ["同样的循环"], "ctrl", mono=True, size=13.5)
    f.arrow((260, 236), (320, 236), (320, 103), (392, 103), both=True, label="ZMQ", at=(320, 170))
    f.arrow((675, 213), (783, 213), c="ctrl", label="广播请求", at=(732, 192))


def trtllm_capacity():
    f = Fig("trtllm-capacity", 960, 322, "两种容量策略：MAX_UTILIZATION 只占用已经写入的 KV，GUARANTEED_NO_EVICT 按最长输出预留")
    k = 7.0
    for gx, title, note, c, reqs in (
            (24, "MAX_UTILIZATION", "只给下一步分配，尽量多放请求", "infer", [(22, 0), (14, 0), (10, 0), (8, 0)]),
            (488, "GUARANTEED_NO_EVICT", "按最长输出预留，进来就一定能跑完", "ctrl", [(22, 8), (14, 12)])):
        f.group(gx, 24, 448, 250, title, c)
        f.text(gx + 20, 76, note, 12.5, "muted", "start")
        f.add(f'<rect x="{gx + 20}" y="98" width="408" height="56" rx="9" fill="{{grid}}" fill-opacity=".6"/>')
        f.text(gx + 20, 176, "GPU 上的 KV 池", 12, "muted", "start")
        x = gx + 23
        for i, (used, rest) in enumerate(reqs):
            f.box(round(x, 1), 101, used * k - 3, 50, f"请求 {'ABCD'[i]}", c="data", size=12.5, rx=6)
            x += used * k
            if rest:
                f.box(round(x, 1), 101, rest * k - 3, 50, "预留", c="gray", size=12.5, rx=6, dash=True)
                x += rest * k
    f.box(44, 200, 408, 52, "满了就挂起队尾请求", "KV 挪到内存；挪不动时释放，之后重算", "train", size=13.5)
    f.box(508, 200, 408, 52, "放不下的新请求在外面等", "已经进来的请求不会被挤掉", "gray", size=13.5)
    f.text(480, 300, "示意图。V2 里没有显式设置策略时，实际运行的是左边这种。", 12.5, "muted")


def trtllm_schedule():
    f = Fig("trtllm-schedule", 960, 372, "V2 调度器的一次调度：先排生成请求，页不够时依次挂起、释放队尾请求，再用剩余预算排 prefill")
    f.group(24, 28, 590, 316, "第一阶段：正在生成的请求", "infer")
    f.box(44, 92, 172, 60, "取下一个请求", "扣 token 预算", "infer")
    f.box(420, 92, 172, 60, "分配一步的 KV", "成功就进批次", "data")
    f.arrow((216, 108), (417, 108))
    f.arrow((420, 136), (219, 136), c="data", label="成功，下一个")
    f.arrow((506, 152), (506, 182), (130, 182), (130, 207), label="页不够", at=(318, 182))
    steps = [("1 挂起队尾", "KV 可以挪到内存", "ctrl"), ("2 释放队尾", "以后重算 prefill", "train"), ("3 挂起自己", "这一步到此为止", "gray")]
    for i, (a, b, c) in enumerate(steps):
        x = 44 + i * 188
        f.box(x, 210, 172, 66, a, b, c)
        if i:
            f.arrow((x - 16, 243), (x - 3, 243))
    f.text(319, 302, "每腾出一次空间就重试分配，成功则回到上面。", 12.5, "muted")
    f.text(319, 324, "默认会自动配内存层，所以第 1 步通常有效。", 12.5, "muted")
    f.group(672, 28, 264, 316, "第二阶段：prefill", "train")
    f.box(692, 72, 224, 60, "查前缀缓存", "命中的部分不占预算", "data")
    f.box(692, 166, 224, 60, "按剩余预算切块", "开启分块时", "train")
    f.box(692, 260, 224, 60, "分配 KV，进批次", "相同前缀的请求错开一步", "data")
    f.arrow((804, 132), (804, 163))
    f.arrow((804, 226), (804, 257))
    f.arrow((614, 186), (669, 186), c="ctrl")
    f.tag(643, 166, "剩余预算", "ctrl.2")


def main():
    for draw in (overview, megatron_step, megatron_1f1b, megatron_optimizer, vllm_process, vllm_step, sglang_process, sglang_overlap,
                 verl_arch, verl_step, verl_sync, slime_loop, slime_sync, rl_step, gpu_memory, scheduling, prefix_index,
                 trtllm_process, trtllm_schedule, trtllm_capacity):
        draw()
    OUT.mkdir(parents=True, exist_ok=True)
    for fig in FIGS:
        for theme in THEMES:
            (OUT / f"{fig.name}-{theme}.svg").write_text(fig.render(theme), encoding="utf-8")
    print(f"{len(FIGS)} 张图，{len(FIGS) * len(THEMES)} 个文件")


if __name__ == "__main__":
    main()
