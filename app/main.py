from __future__ import annotations

from typing import List

from fastapi import FastAPI, UploadFile, File
from loguru import logger

from app.config import get_settings
from app.models.schemas import (
    UploadPDFResponse,
    QueryRequest,
    QueryResponse,
    RAGasEvalRequest,
    RAGasEvalResult,
)
from app.services.ocr_dots import run_ocr
from app.services.parser_markdown import parse_markdown
from app.services.embedding_text import embed_text_batch
from app.services.embedding_image import embed_image_batch
from app.services.milvus_client import DocEmbedding, upsert_documents
from app.services.graph_rag import query as graph_rag_query
from app.services.ragas_eval import evaluate_rag
from app.utils.file_io import save_upload_files, generate_task_id
from pathlib import Path


settings = get_settings()
app = FastAPI(title=settings.app_name, debug=settings.debug)


@app.post("/upload_pdfs", response_model=UploadPDFResponse)
async def upload_pdfs(files: List[UploadFile] = File(...)) -> UploadPDFResponse:  # noqa: B008
    """
    批量上传 PDF：
    1. 保存到本地；
    2. 调用 Dots.OCR（或占位）生成 Markdown；
    3. 返回 task_id 与 Markdown 文件列表。
    """
    logger.info(f"收到 {len(files)} 个 PDF 上传请求")
    saved_pdfs = save_upload_files(files, settings.pdf_dir)

    md_files: List[str] = []
    for p in saved_pdfs:
        mds = await run_ocr(p)
        md_files.extend(str(m) for m in mds)

    task_id = generate_task_id()
    logger.info(f"upload_pdfs 完成，task_id={task_id}, md_files={len(md_files)}")
    return UploadPDFResponse(
        task_id=task_id,
        pdf_files=[str(p) for p in saved_pdfs],
        md_files=md_files,
    )


@app.post("/ingest_markdown")
async def ingest_markdown(md_files: List[str]) -> dict:
    """
    读取 Markdown 列表，解析文本与图片，向量化并写入 Milvus。
    这是一个简单的全量入库接口。
    """
    logger.info(f"开始入库 Markdown 文件，共 {len(md_files)} 个")
    all_texts: List[str] = []
    text_metas = []
    all_images: List[str] = []
    image_metas = []

    for md in md_files:
        # ✅ 统一转换为 Path，不再用 startswith("data") 判断
        md_path = Path(md)
        parsed = parse_markdown(md_path)

        for tc in parsed["text_chunks"]:
            all_texts.append(tc.text)
            meta = dict(tc.metadata)
            meta["content"] = tc.text
            text_metas.append(meta)
        for img in parsed["image_items"]:
            all_images.append(img.src)
            image_metas.append(dict(img.metadata))

    # 文本向量化
    text_embs = await embed_text_batch(all_texts)
    text_docs: List[DocEmbedding] = []
    for i, (vec, meta) in enumerate(zip(text_embs, text_metas, strict=False)):
        text_docs.append(
            DocEmbedding(
                id=f"text-{i}",
                vector=vec,
                modality="text",
                metadata=meta,
            )
        )

    # 图像向量化
    image_docs: List[DocEmbedding] = []
    if all_images:
        image_embs = await embed_image_batch(all_images)
        for i, (vec, meta) in enumerate(zip(image_embs, image_metas, strict=False)):
            image_docs.append(
                DocEmbedding(
                    id=f"image-{i}",
                    vector=vec,
                    modality="image",
                    metadata=meta,
                )
            )

    docs = text_docs + image_docs
    upsert_documents(docs)
    logger.info(f"Ingest 完成：文本 {len(text_docs)} 条，图像 {len(image_docs)} 条")
    return {"inserted_text": len(text_docs), "inserted_image": len(image_docs)}


@app.post("/query", response_model=QueryResponse)
async def query_rag(req: QueryRequest) -> QueryResponse:
    """
    RAG / GraphRAG 查询接口。
    """
    result = await graph_rag_query(
        query_text=req.query_text,
        top_k=req.top_k,
        use_graph_rag=req.use_graph_rag,
    )
    return QueryResponse(
        answer=result["answer"],
        contexts=result["contexts"],
        graph_nodes=result["graph_nodes"],
    )


@app.post("/evaluate_rag", response_model=RAGasEvalResult)
async def evaluate_rag_api(req: RAGasEvalRequest) -> RAGasEvalResult:
    """
    RAGas 评估接口（当前为占位实现）。
    """
    result = evaluate_rag(req.samples)
    return RAGasEvalResult(metrics=result["metrics"], details=result.get("details"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)


