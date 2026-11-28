from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SENTENCE_END = "。！？!?\n"
NO_HEADING = "(无标题)"
_MIN_CHUNK_RATIO = 0.5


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

def _stable_id(path: str, heading: str, ordinal: int) -> str:
    raw = f"{path}|{heading}|{ordinal}".encode()
    return hashlib.sha1(raw).hexdigest()[:16]


def split_sections(markdown: str) -> list[_Section]:
    lines = markdown.splitlines(keepends=True)
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    cur_lines: list[str] = []
    cur_line_no = 1
    in_code = False
    saw_heading = False


    def flush() -> None:
        body = "".join(cur_lines).strip()
        if not body:
            cur_lines.clear()
            return
        non_empty = [ln for ln in cur_lines if ln.strip()]
        if len(non_empty) == 1 and _HEADING_RE.match(non_empty[0].rstrip("\n")):
            cur_lines.clear()
            return
        heading = " > ".join(t for _, t in stack) or NO_HEADING
        sections.append(_Section(heading_path=heading, text=body, line_start=cur_line_no))
        cur_lines.clear()

    for idx, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            in_code = not in_code
            cur_lines.append(line)
            continue

        match = None if in_code else _HEADING_RE.match(line.rstrip("\n"))
        if match:
            flush()
            saw_heading = True
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
            cur_line_no = idx
            cur_lines.append(line)
        else:
            cur_lines.append(line)

    flush()
    if not sections and markdown.strip() and not saw_heading:
        sections.append(_Section(NO_HEADING, markdown.strip(), 1))
    return sections


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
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
        i = max(end - overlap, i + 1)
    return out


def split_markdown(
    markdown: str,
    path: str,
    max_chars: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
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
