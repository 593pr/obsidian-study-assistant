"""Markdown 感知切块。

和 PDF 的区别：PDF 只能按页切（切点由排版决定），Markdown 有天然的标题层级。
按标题分节意味着每个 chunk 语义自洽，而不是从一段话中间劈开。

三个容易翻车的点，都做了处理：
1. 代码块里的 `# 注释` 不是标题 —— 扫描时跳过 fenced code block
2. 超长段落硬切时优先在句号/换行处断开，不在词语中间劈
3. 相邻 chunk 的 overlap 必须保证「索引前进」，否则死循环

为什么不用字符偏移做引用：切块过程会 strip、合并，偏移只能算近似值，
生成的「第 1234 字符」既不准也不好用。这里改用 `[[文件名#标题]]`，
在 Obsidian 里可以直接点击跳转 —— 引用要能验证，不能只是个装饰。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$") #匹配 Markdown 标题的正则表达式，捕获标题级别和标题文本
_FENCE_RE = re.compile(r"^\s*(```|~~~)") #匹配 Markdown 代码块的正则表达式，捕获代码块的起始和结束标记
_SENTENCE_END = "。！？!?\n"  #匹配句子结束的标点符号，包括中文句号、感叹号、问号以及换行符
NO_HEADING = "(无标题)"
_MIN_CHUNK_RATIO = 0.5  # 短于 max_chars 一半的尾块并到前一块，避免碎片


@dataclass(slots=True)
class Chunk:
    id: str
    path: str
    heading: str
    text: str
    ordinal: int
    line_start: int

    @property
    def ref(self) -> str:
        """Obsidian 可跳转引用。

        用 PurePosixPath 而不是 Path：路径在索引里统一存成正斜杠格式，
        否则 Windows 上算出来的 stem 和 Linux CI 上不一致，chunk id 会对不上。

        锚点只用**叶子标题**。Obsidian 的链接语法是 `[[文件#标题]]`，
        它不认 `A > B` 这种层级路径 —— 写全路径点开是找不到锚点的。
        完整层级保留在 heading 字段里，用来在编码时给向量加语义前缀。
        """
        stem = PurePosixPath(self.path).stem
        if self.heading == NO_HEADING:
            return f"[[{stem}]]"
        anchor = self.heading.split(" > ")[-1]
        return f"[[{stem}#{anchor}]]"

    @property
    def char_len(self) -> int:
        return len(self.text)


@dataclass(slots=True)
class _Section:
    heading_path: str
    text: str
    line_start: int

#由 路径 + 标题 + 序号 做 SHA1 取前 16 位。同一内容永远同一 ID，是实现增量索引（只重切变更部分）的基础。
def _stable_id(path: str, heading: str, ordinal: int) -> str:
    raw = f"{path}|{heading}|{ordinal}".encode()
    return hashlib.sha1(raw).hexdigest()[:16]


def split_sections(markdown: str) -> list[_Section]:
    """按标题切节，维护层级栈生成 `一级 > 二级` 路径。

    代码块内的行一律当正文，不参与标题判定 —— 否则 Python 注释会被当成标题。
    """
    #每行保留 \n
    lines = markdown.splitlines(keepends=True)
    sections: list[_Section] = []
    #标题层级栈：[(level, title), ...]，level 1~6，title 去掉 # 和首尾空格
    stack: list[tuple[int, str]] = []
    cur_lines: list[str] = []
    cur_line_no = 1
    in_code = False
    saw_heading = False


    #把 cur_lines 里攒的原始行，经过"去空 → 判废节 → 拼标题路径"三步，包装成一个 _Section 追加到 sections，然后清空缓冲，为下一节让路。
    def flush() -> None:
        body = "".join(cur_lines).strip()
        if not body:
            cur_lines.clear()
            return
        # 只有一行且是标题 → 这个「节」其实是空节，丢掉。
        # 否则 `# 大标题` 紧跟 `## 小标题` 时会产出一个只有标题的废块。
        non_empty = [ln for ln in cur_lines if ln.strip()]
        if len(non_empty) == 1 and _HEADING_RE.match(non_empty[0].rstrip("\n")):
            cur_lines.clear()
            return
        heading = " > ".join(t for _, t in stack) or NO_HEADING
        sections.append(_Section(heading_path=heading, text=body, line_start=cur_line_no))
        cur_lines.clear()

    for idx, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            # 代码块的起止行，切换状态每行保留
            in_code = not in_code
            # 代码块内的行不参与标题判定，直接攒到 cur_lines
            cur_lines.append(line)
            continue

        # 代码块外的行才参与标题判定
        match = None if in_code else _HEADING_RE.match(line.rstrip("\n"))
        if match:
            flush()
            # 只要有标题就算「有标题文档」，兜底逻辑就不触发
            saw_heading = True
            #标题层级 = # 的数量，标题文本 = 去掉 # 和首尾空格的内容
            level = len(match.group(1))
            #标题层级栈里比当前标题级别高或相等的都 pop 掉，保证栈顶是当前标题的父级
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
            # 记录当前节的起始行号
            cur_line_no = idx
            cur_lines.append(line)  # 标题留给正文：命中标题是强相关信号
        else:
            cur_lines.append(line)

    flush()
    # 兜底只对「整篇没有标题」的文档生效。
    # 如果文档有标题但每个节都空（比如只写了一个 `# A` 就保存了），
    # 那不是「无标题文档」，是「没有正文」—— 应该切出 0 块。
    # 旧版会在这里产出一个正文就是 `# A` 的废块，且永远不会被增量索引清掉。
    if not sections and markdown.strip() and not saw_heading:
        sections.append(_Section(NO_HEADING, markdown.strip(), 1))
    return sections


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """超长段落切成若干块，尽量在句末断开。"""
    if len(text) <= max_chars:
        return [text]

    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + max_chars, n)
        if end < n:
            floor = i + int(max_chars * _MIN_CHUNK_RATIO)
            cut = -1
            for punct in _SENTENCE_END:
                cut = max(cut, text.rfind(punct, floor, end))
            if cut > floor:
                end = cut + 1
        out.append(text[i:end])
        if end >= n:
            break
        # 必须至少前进 1 个字符，否则 overlap 过大时原地打转
        i = max(end - overlap, i + 1)
    return out


def split_markdown(
    markdown: str,
    path: str,
    max_chars: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    """把一篇 md 切成 chunk 列表。

    流程：按标题分节 → 节内按空行分段 → 超长段硬切 → 累积到 max_chars 打包。
    chunk 不跨标题 —— 跨节的 chunk 无法给出一个诚实的引用位置。
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须为正数")
    if overlap >= max_chars:
        raise ValueError("overlap 必须小于 max_chars")

    chunks: list[Chunk] = []
    for section in split_sections(markdown):
        pieces: list[str] = []
        for para in re.split(r"\n\s*\n", section.text):
            para = para.strip()
            if para:
                pieces.extend(_split_long(para, max_chars, overlap))

        merged: list[str] = []
        buf = ""
        for piece in pieces:
            if not buf:
                buf = piece
            elif len(buf) + len(piece) + 2 <= max_chars:
                buf = f"{buf}\n\n{piece}"
            else:
                merged.append(buf)
                buf = piece
        if buf:
            # 尾块小就并入前一块，但前提是并完不超 max_chars —— 否则硬约束被破坏
            can_merge = (
                merged
                and len(buf) < max_chars * _MIN_CHUNK_RATIO
                and len(merged[-1]) + len(buf) + 2 <= max_chars
            )
            if can_merge:
                merged[-1] = f"{merged[-1]}\n\n{buf}"
            else:
                merged.append(buf)

        for ordinal, text in enumerate(merged):
            chunks.append(
                Chunk(
                    id=_stable_id(path, section.heading_path, ordinal),
                    path=path,
                    heading=section.heading_path,
                    text=text,
                    ordinal=ordinal,
                    line_start=section.line_start,
                )
            )
    return chunks
