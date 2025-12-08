"""
Markdown 解析与文本/图片内容识别 + 切分。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

from langchain.text_splitter import MarkdownHeaderTextSplitter

from app.config import get_settings


settings = get_settings()

IMAGE_PATTERN = re.compile(r"!\[(?P<alt>.*?)\]\((?P<src>.*?)\)")


@dataclass
class TextChunk:
    text: str
    metadata: Dict[str, Any]


@dataclass
class ImageItem:
    alt: str
    src: str
    metadata: Dict[str, Any]


def _semantic_chunk(text: str, max_length: int = 500) -> List[str]:
    """
    简单的语义分块占位实现：按 max_length 粗略切分。
    将来可以替换为真正的基于 embedding 的语义分块。
    """
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_length, len(text))
        chunks.append(text[start:end])
        start = end
    return chunks


def parse_markdown(md_path: Path) -> dict[str, List]:
    """
    解析单个 Markdown 文件：
    - 文本/表格：使用 MarkdownHeaderTextSplitter 切分，>1000 长度则再语义分块；
    - 图片：识别 Markdown 图片标签。
    """
    raw = md_path.read_text(encoding="utf-8")

    # 1. 先切出所有图片标签
    image_items: List[ImageItem] = []
    for match in IMAGE_PATTERN.finditer(raw):
        alt = match.group("alt")
        src = match.group("src")
        image_items.append(
            ImageItem(
                alt=alt,
                src=src,
                metadata={"source_md": str(md_path), "type": "image"},
            )
        )

    # 2. 使用 MarkdownHeaderTextSplitter 对文本做标题切分
    headers = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
    docs = splitter.split_text(raw)

    text_chunks: List[TextChunk] = []
    for idx, doc in enumerate(docs):
        content = doc.page_content
        metadata = doc.metadata or {}
        metadata.update({"source_md": str(md_path), "chunk_index": idx, "type": "text"})

        if len(content) <= 1000:
            text_chunks.append(TextChunk(text=content, metadata=metadata))
        else:
            # 使用简单语义分块占位
            sub_chunks = _semantic_chunk(content, max_length=500)
            for sub_idx, sub in enumerate(sub_chunks):
                sub_meta = dict(metadata)
                sub_meta["sub_index"] = sub_idx
                text_chunks.append(TextChunk(text=sub, metadata=sub_meta))

    return {
        "text_chunks": text_chunks,
        "image_items": image_items,
    }


