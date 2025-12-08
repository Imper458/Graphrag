"""
Milvus 读写封装。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal

import numpy as np
from loguru import logger
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from app.config import get_settings


settings = get_settings()


@dataclass
class DocEmbedding:
    id: str
    vector: np.ndarray
    modality: Literal["text", "image"]
    metadata: Dict[str, Any]


def _connect() -> None:
    if "default" in connections.list_connections():
        return
    connections.connect(
        alias="default",
        host=settings.milvus_host,
        port=settings.milvus_port,
        user=settings.milvus_user,
        password=settings.milvus_password,
    )
    logger.info(f"已连接 Milvus: {settings.milvus_host}:{settings.milvus_port}")


def _get_or_create_collection() -> Collection:
    _connect()
    name = settings.milvus_collection
    if not utility.has_collection(name):
        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.VARCHAR,
                is_primary=True,
                auto_id=False,
                max_length=64,
            ),
            FieldSchema(
                name="vector",
                dtype=DataType.FLOAT_VECTOR,
                dim=settings.milvus_dim,
            ),
            FieldSchema(
                name="modality",
                dtype=DataType.VARCHAR,
                max_length=16,
            ),
            FieldSchema(
                name="metadata",
                dtype=DataType.JSON,
            ),
        ]
        schema = CollectionSchema(fields=fields, description="GraphRAG multimodal embeddings")
        collection = Collection(name=name, schema=schema)
        index_params = {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024},
        }
        collection.create_index(field_name="vector", index_params=index_params)
        logger.info(f"创建 Milvus collection: {name}")
    collection = Collection(name=name)
    collection.load()
    return collection


def upsert_documents(documents: List[DocEmbedding]) -> None:
    if not documents:
        return
    collection = _get_or_create_collection()

    ids = [d.id for d in documents]
    vectors = [d.vector.tolist() for d in documents]
    modalities = [d.modality for d in documents]
    metadatas = [d.metadata for d in documents]

    data = [ids, vectors, modalities, metadatas]
    mr = collection.insert(data)
    logger.info(f"Milvus 插入 {len(documents)} 条，结果: {mr.primary_keys}")


def search_embeddings(
    query_vectors: np.ndarray,
    top_k: int = 5,
    modality: Literal["text", "image", "any"] = "any",
) -> List[Dict[str, Any]]:
    if query_vectors.size == 0:
        return []
    collection = _get_or_create_collection()

    anns_field = "vector"
    search_params = {"metric_type": "IP", "params": {"nprobe": 16}}
    expr = None
    if modality != "any":
        expr = f'modality == "{modality}"'

    results = collection.search(
        data=query_vectors.tolist(),
        anns_field=anns_field,
        param=search_params,
        limit=top_k,
        expr=expr,
        output_fields=["id", "modality", "metadata"],
    )
    hits = []
    for hits_group in results:
        for hit in hits_group:
            hits.append(
                {
                    "id": hit.entity.get("id"),
                    "modality": hit.entity.get("modality"),
                    "metadata": hit.entity.get("metadata"),
                    "score": float(hit.score),
                }
            )
    return hits


