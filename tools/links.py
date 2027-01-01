#!/usr/bin/env python3
"""检查或更新文档里的源码链接。

文档中的源码链接形如 [`Class.method`](https://github.com/<repo>/blob/<sha>/<path>#L10-L20)，
链接文字是符号名，行号由源码解析得到，不手写。

  python3 tools/links.py check  [源码目录]   链接文字与固定 commit 下的定义逐条核对
  python3 tools/links.py relink [源码目录]   升级 sources.json 的 sha 并重新拉取后，重算行号；
                                            报告已经移动或消失的符号，由人来改正文

源码目录默认为 ./sources，由 tools/fetch_sources.sh 生成。只用标准库。
"""
import ast
import functools
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCES = json.loads((ROOT / "tools/sources.json").read_text())
BY_REPO = {s["repo"]: (d, s["sha"]) for d, s in SOURCES.items()}
LINK = re.compile(
    r"\[`([^`\]]+)`\]\(https://github\.com/([\w.-]+/[\w.-]+)/blob/([0-9a-f]{40})/([^)#\s]+)(?:#L(\d+)-L(\d+))?\)"
)


@functools.lru_cache(maxsize=None)
def python_symbols(path):
    """{限定名: (起始行, 结束行)}；同名定义（如 overload）取最后一个。"""
    table = {}

    def walk(body, prefix):
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                table[prefix + node.name] = (node.lineno, node.end_lineno)
                if isinstance(node, ast.ClassDef):
                    walk(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.If, ast.Try)):
                walk(node.body + node.orelse, prefix)

    walk(ast.parse(path.read_text(encoding="utf-8")).body, "")
    return table


@functools.lru_cache(maxsize=None)
def rust_symbols(path):
    """Rust 只支持 struct / fn 名，结束行取同缩进的右花括号。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    table = {}
    for i, line in enumerate(lines):
        m = re.match(r"(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:fn|struct)\s+(\w+)", line)
        if m and m[2] not in table:
            end = next((j for j in range(i, len(lines)) if lines[j].startswith(m[1] + "}")), i)
            table[m[2]] = (i + 1, end + 1)
    return table


@functools.lru_cache(maxsize=None)
def cpp_symbols(path):
    """C++ 只支持顶层的 class / struct 定义，结束行取顶格的 `};`。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    table = {}
    for i, line in enumerate(lines):
        m = re.match(r"(?:class|struct)\s+(\w+)[^;]*$", line)
        if m:
            table[m[1]] = (i + 1, next(j for j in range(i, len(lines)) if lines[j].startswith("};")) + 1)
    return table


def symbols(path):
    return {".py": python_symbols, ".rs": rust_symbols}.get(path.suffix, cpp_symbols)(path)


def resolve(src, directory, path, text):
    """返回 (起, 止)；整文件链接返回 None；找不到抛 LookupError。"""
    file = src / directory / path
    if not file.exists():
        raise LookupError("文件不存在")
    if text == file.name or text == path:
        return None
    table = symbols(file)
    if text not in table:
        raise LookupError("符号不存在")
    return table[text]


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("check", "relink"):
        sys.exit(__doc__)
    mode = sys.argv[1]
    src = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "sources")
    errors, total = [], 0

    for directory, spec in SOURCES.items():
        head = subprocess.run(
            ["git", "-C", str(src / directory), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head != spec["sha"]:
            errors.append(f"{directory}: 本地是 {head or '空'}，sources.json 要求 {spec['sha']}")

    for doc in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        content = doc.read_text(encoding="utf-8")

        def visit(m):
            nonlocal total
            total += 1
            text, repo, sha, path, start, end = m.groups()
            where = f"{doc.relative_to(ROOT)}:{content[: m.start()].count(chr(10)) + 1} {text} ({path})"
            if repo not in BY_REPO:
                errors.append(f"{where}: 未登记的仓库 {repo}")
                return m[0]
            directory, pinned = BY_REPO[repo]
            try:
                span = resolve(src, directory, path, text)
            except LookupError as e:
                errors.append(f"{where}: {e}")
                return m[0]
            if mode == "check":
                actual = (int(start), int(end)) if start else None
                if sha != pinned:
                    errors.append(f"{where}: sha 与 sources.json 不一致")
                elif actual != span:
                    errors.append(f"{where}: 行号 {actual}，实际 {span}")
            anchor = f"#L{span[0]}-L{span[1]}" if span else ""
            return f"[`{text}`](https://github.com/{repo}/blob/{pinned}/{path}{anchor})"

        updated = LINK.sub(visit, content)
        # 没被上面的格式覆盖到的固定 commit 链接也要报出来，避免漏检。
        loose = len(re.findall(r"github\.com/[^)\s]+/blob/", content)) - len(LINK.findall(content))
        if loose:
            errors.append(f"{doc.name}: 有 {loose} 个源码链接不符合约定格式")
        if mode == "relink":
            doc.write_text(updated, encoding="utf-8")

    print("\n".join(errors) or "全部通过", f"\n共 {total} 个源码链接，{len(errors)} 个问题")
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
