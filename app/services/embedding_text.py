"""
使用 gem-Qwen2-VL 文本接口进行文本向量化。

如果未配置真实 API，则退回到随机向量占位，方便本地调试后续流程。
"""

from __future__ import annotations

from typing import Iterable, List

import numpy as np
import httpx
from loguru import logger

from app.config import get_settings


settings = get_settings()


async def embed_text_batch(text_list: Iterable[str]) -> np.ndarray:
    texts: List[str] = list(text_list)
    if not texts:
        return np.empty((0, settings.milvus_dim), dtype="float32")

    if settings.gem_api_base and settings.gem_api_key:
        try:
            async with httpx.AsyncClient(base_url=settings.gem_api_base, timeout=60) as client:
                payload = {
                    "model": settings.gem_text_embedding_model,
                    "input": texts,
                }
                headers = {"Authorization": f"Bearer {settings.gem_api_key}"}
                resp = await client.post("/embeddings", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            embeddings = [item["embedding"] for item in data.get("data", [])]
            arr = np.array(embeddings, dtype="float32")
            logger.info(f"文本向量化完成: {arr.shape}")
            return arr
        except Exception as exc:  # noqa: BLE001
            logger.error(f"真实文本向量化调用失败，将退回随机向量: {exc}")

    # 占位：随机向量
    logger.warning("使用随机文本向量（未配置 gem-Qwen2-VL 文本接口）")
    return np.random.randn(len(texts), settings.milvus_dim).astype("float32")


