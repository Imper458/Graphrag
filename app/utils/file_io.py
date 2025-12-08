from pathlib import Path
from typing import Iterable, List
from uuid import uuid4

from fastapi import UploadFile

from app.config import get_settings


settings = get_settings()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_upload_files(files: Iterable[UploadFile], target_dir: Path) -> List[Path]:
    """
    保存上传的文件到指定目录，返回保存后的路径列表。
    """
    ensure_dir(target_dir)
    saved_paths: List[Path] = []
    for f in files:
        dest = target_dir / f.filename
        with dest.open("wb") as out:
            out.write(f.file.read())
        saved_paths.append(dest)
    return saved_paths


def generate_task_id() -> str:
    return uuid4().hex


def pdf_to_md_name(pdf_path: Path) -> Path:
    """
    简单把 .pdf 改为 .md，用于占位或 OCR 输出。
    """
    return settings.md_dir / (pdf_path.stem + ".md")


