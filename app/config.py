from pydantic_settings import BaseSettings
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    # 基础服务配置
    app_name: str = "GraphRAG Multimodal RAG Service"
    debug: bool = True

    # 存储路径
    base_data_dir: Path = Path("data")
    pdf_dir: Path = base_data_dir / "pdf"
    md_dir: Path = base_data_dir / "md"
    image_dir: Path = base_data_dir / "images"

    # Dots.OCR 配置（可根据实际情况调整为 HTTP 或本地命令）
    dots_ocr_endpoint: str | None = None  # 如 http://localhost:8001/ocr
    dots_ocr_cmd: str | None = None       # 如 "dots-ocr-cli"

    # Milvus 配置
    milvus_host: str = "localhost"
    milvus_port: str = "19530"
    milvus_user: str | None = None
    milvus_password: str | None = None
    milvus_collection: str = "graphrag_multimodal"
    milvus_dim: int = 1024

    # gem-Qwen2-VL 模型配置（示例为 OpenAI 风格接口）
    gem_api_base: str | None = None
    gem_api_key: str | None = None
    gem_text_embedding_model: str = "gem-qwen2-vl-text"
    gem_image_embedding_model: str = "gem-qwen2-vl-image"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    settings = Settings()
    # 确保目录存在
    settings.base_data_dir.mkdir(parents=True, exist_ok=True)
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    settings.md_dir.mkdir(parents=True, exist_ok=True)
    settings.image_dir.mkdir(parents=True, exist_ok=True)
    return settings


