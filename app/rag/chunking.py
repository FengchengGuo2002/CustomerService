"""Markdown 知识文档切分。

规则：
- 取第一个一级标题作为文档标题；
- 按二级及以下标题分节，小节标题进入 `section` 元数据；
- 小节内按空行分段，合并到不超过 `CHUNK_MAX_CHARS` 字符；
- 超长段落按固定窗口切分，相邻窗口保留 `CHUNK_OVERLAP_CHARS` 字符重叠。
"""

import re
from pathlib import Path

from app.rag.models import KnowledgeChunk

CHUNK_MAX_CHARS = 800
CHUNK_OVERLAP_CHARS = 80

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_BLANK_LINE_RE = re.compile(r"\n\s*\n")


def _split_title_and_sections(text: str) -> tuple[str | None, list[tuple[str, str]]]:
    """把 Markdown 拆成文档标题和各小节 `(小节标题, 正文)`。"""
    lines = text.splitlines()
    title: str | None = None
    body_lines: list[str] = []
    for line in lines:
        match = _HEADING_RE.match(line)
        if match and len(match.group(1)) == 1 and title is None:
            title = match.group(2)
            continue
        body_lines.append(line)

    sections: list[tuple[str, str]] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            sections.append((current_heading or "正文", content))
        buffer.clear()

    for line in body_lines:
        match = _HEADING_RE.match(line)
        if match and len(match.group(1)) >= 2:
            flush()
            current_heading = match.group(2)
        else:
            buffer.append(line)
    flush()
    return title, sections


def _split_long_paragraph(paragraph: str) -> list[str]:
    """把超长段落切成窗口，相邻窗口保留固定字符重叠。"""
    pieces: list[str] = []
    start = 0
    while start < len(paragraph):
        end = min(start + CHUNK_MAX_CHARS, len(paragraph))
        pieces.append(paragraph[start:end])
        if end == len(paragraph):
            break
        start = end - CHUNK_OVERLAP_CHARS
    return pieces


def _split_section(section_text: str) -> list[str]:
    """把一个小节正文切成不超过上限的切片。"""
    chunks: list[str] = []
    current = ""
    for paragraph in (p.strip() for p in _BLANK_LINE_RE.split(section_text)):
        if not paragraph:
            continue
        if len(paragraph) > CHUNK_MAX_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_paragraph(paragraph))
            continue
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= CHUNK_MAX_CHARS:
            current = candidate
        else:
            chunks.append(current)
            current = paragraph
    if current:
        chunks.append(current)
    return chunks


def chunk_markdown(text: str, source: str) -> list[KnowledgeChunk]:
    """把一份 Markdown 文档切成带来源元数据的知识切片。"""
    doc_title, sections = _split_title_and_sections(text)
    title = doc_title or Path(source).stem
    stem = Path(source).stem
    chunks: list[KnowledgeChunk] = []
    for section_name, section_text in sections:
        for content in _split_section(section_text):
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"{stem}#{len(chunks) + 1}",
                    source=source,
                    title=title,
                    section=section_name,
                    content=content,
                )
            )
    return chunks
