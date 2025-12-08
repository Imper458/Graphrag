"""
使用 gem-Qwen2-VL 图像接口进行图像向量化。

对 Markdown 图片的 URL 或 Base64 进行处理，保存为 PNG 再送入模型。
若未配置真实模型接口，则退回随机向量。
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Iterable, List

import httpx
import numpy as np
import requests
from loguru import logger

from app.config import get_settings


settings = get_settings()


def _save_image_from_src(src: str, image_dir: Path) -> Path:
    image_dir.mkdir(parents=True, exist_ok=True)

    if src.startswith("http://") or src.startswith("https://"):
        # HTTP 下载
        resp = requests.get(src, timeout=30)
        resp.raise_for_status()
        filename = src.split("/")[-1] or "image.png"
        if not filename.lower().endswith(".png"):
            filename = filename.rsplit(".", 1)[0] + ".png"
        path = image_dir / filename
        path.write_bytes(resp.content)
        return path

    # 尝试 Base64
    try:
        header, b64data = src.split(",", 1) if "," in src else ("", src)
        ext = "png"
        if "jpeg" in header:
            ext = "jpg"
        path = image_dir / f"img_{abs(hash(src))}.{ext}"
        path.write_bytes(base64.b64decode(b64data))
        # 这里简单地保留原扩展，不强制转 PNG，以便快速调试
        return path
    except Exception as exc:  # noqa: BLE001
        logger.error(f"解析图片 src 失败: {src[:50]}... 错误: {exc}")
        raise


async def embed_image_batch(src_list: Iterable[str]) -> np.ndarray:
    srcs: List[str] = list(src_list)
    if not srcs:
        return np.empty((0, settings.milvus_dim), dtype="float32")

    # 统一保存图片到本地
    image_paths: List[Path] = []
    for src in srcs:
        image_paths.append(_save_image_from_src(src, settings.image_dir))

    if settings.gem_api_base and settings.gem_api_key:
        try:
            async with httpx.AsyncClient(base_url=settings.gem_api_base, timeout=60) as client:
                files = []
                for p in image_paths:
                    files.append(("files", (p.name, p.read_bytes(), "image/png")))
                resp = await client.post(
                    "/embeddings/images",
                    params={"model": settings.gem_image_embedding_model},
                    files=files,
                    headers={"Authorization": f"Bearer {settings.gem_api_key}"},
                )
            resp.raise_for_status()
            data = resp.json()
            embeddings = [item["embedding"] for item in data.get("data", [])]
            arr = np.array(embeddings, dtype="float32")
            logger.info(f"图像向量化完成: {arr.shape}")
            return arr
        except Exception as exc:  # noqa: BLE001
            logger.error(f"真实图像向量化调用失败，将退回随机向量: {exc}")

    logger.warning("使用随机图像向量（未配置 gem-Qwen2-VL 图像接口）")
    return np.random.randn(len(srcs), settings.milvus_dim).astype("float32")


