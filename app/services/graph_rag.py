"""
GraphRAG 相关逻辑：基于向量检索 + 图扩展的问答。

这里实现一个最小可运行版本：
- 先用文本向量化 query，再在 Milvus 中做向量检索；
- 预留图结构扩展接口，当前简单返回检索结果作为上下文。
"""

from __future__ import annotations

from typing import Any, Dict, List

from loguru import logger

from app.models.schemas import RetrievedContext
from app.services.embedding_text import embed_text_batch
from app.services.milvus_client import search_embeddings


async def query(
    query_text: str,
    top_k: int = 5,
    use_graph_rag: bool = True,  # noqa: FBT001, FBT002
) -> dict[str, Any]:
    # 1. 对 query 做文本向量化
    q_vec = await embed_text_batch([query_text])

    # 2. Milvus 向量检索（暂不区分模态，后续可扩展）
    hits = search_embeddings(q_vec, top_k=top_k, modality="any")

    contexts: List[RetrievedContext] = []
    for h in hits:
        meta = h.get("metadata") or {}
        content = meta.get("content", "")
        contexts.append(
            RetrievedContext(
                id=h.get("id", ""),
                modality=h.get("modality", ""),
                score=h.get("score", 0.0),
                content=content,
                metadata=meta,
            )
        )

    # 3. 图结构扩展占位：当前直接把检索到的上下文作为“图节点”
    graph_nodes: List[Dict[str, Any]] = []
    if use_graph_rag:
        for c in contexts:
            graph_nodes.append(
                {
                    "id": c.id,
                    "modality": c.modality,
                    "score": c.score,
                }
            )
    logger.info(f"GraphRAG 查询完成，命中 {len(contexts)} 条")

    # 4. 简单用拼接上下文模拟答案（实际应调用 LLM）
    joined_context = "\n\n".join([c.content for c in contexts if c.content])
    answer = f"【占位答案】根据检索到的内容，总结如下：\n\n{joined_context[:1500]}"

    return {
        "answer": answer,
        "contexts": contexts,
        "graph_nodes": graph_nodes if use_graph_rag else None,
    }


