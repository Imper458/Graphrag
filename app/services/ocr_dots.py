"""
Dots.OCR 调用封装。

这里提供两种占位实现：
- 如果配置了 HTTP endpoint，则以 HTTP 方式调用远程 OCR 服务；
- 如果未配置，则生成一个简单的 Markdown 占位文件，方便本地调试整个流水线。
"""

from pathlib import Path
from typing import List

import httpx
from loguru import logger

from app.config import get_settings
from app.utils.file_io import pdf_to_md_name


settings = get_settings()


async def run_ocr(pdf_path: Path) -> List[Path]:
    """
    对单个 PDF 运行 Dots.OCR，返回生成的 Markdown 文件路径列表。
    """
    # 优先使用 HTTP 接口
    if settings.dots_ocr_endpoint:
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                files = {"file": (pdf_path.name, pdf_path.read_bytes(), "application/pdf")}
                resp = await client.post(settings.dots_ocr_endpoint, files=files)
            resp.raise_for_status()
            data = resp.json()
            md_files = []
            for item in data.get("markdown_files", []):
                md_path = Path(item)
                md_files.append(md_path)
            logger.info(f"Dots.OCR HTTP 完成: {pdf_path} -> {md_files}")
            return md_files
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Dots.OCR HTTP 调用失败，将退回占位实现: {exc}")

    # 占位：直接生成一个简单 Markdown 文件，内容只包含文件名，方便调试后续流程
    md_path = pdf_to_md_name(pdf_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    if not md_path.exists():
        md_path.write_text(f"# 占位 OCR 结果\n\n源文件: {pdf_path.name}\n\n", encoding="utf-8")
    logger.warning(f"使用占位 OCR 输出: {pdf_path} -> {md_path}")
    return [md_path]


