<!-- 69cd7ce5-3566-4300-9f8f-86a9076859b8 2db694f9-919c-490d-ac2a-eef98d9a6e48 -->
# 基于 graphRAG 的多模态 RAG 系统开发计划（Python + FastAPI）

## 一、整体架构设计

- **后端框架**: 使用 `FastAPI` 提供 API（PDF 上传、索引构建、检索问答、评估触发）。
- **数据流**:

1. 批量上传 PDF → 调用 Dots.OCR → 生成 Markdown 文件列表
2. 读取单个 Markdown → 解析为文本/表格块与图片标签块
3. 文本/表格：`MarkdownHeaderTextSplitter` 按标题切割 → 长片段再用 `SemanticChunk` 细分
4. 图片：提取 Markdown 图片标签 URL/base64 → 下载/解码 → 保存 PNG
5. 文本 & 图片分别用 `gem-Qwen2-VL` 生成向量 → 写入 Milvus
6. 基于 Milvus 检索 + graphRAG 推理 + 多模态 RAG 生成答案
7. 使用 RAGas 对问答效果进行离线评估

- **存储与组件**: 原始文件在本地磁盘/对象存储；向量在 Milvus；可选一个轻量 DB（SQLite/Postgres）存元数据与任务状态。

## 二、环境与依赖准备

- **Python 环境**:
- 创建虚拟环境（`venv` 或 `conda`），Python ≥ 3.10。
- **核心依赖（示例）**:
- Web/API: `fastapi`, `uvicorn[standard]`
- 文档&切分: `markdown`, `python-magic`, `langchain`/`langchain-text-splitters` 或等价组件（含 `MarkdownHeaderTextSplitter`）
- 语义切分: 自定义 `SemanticChunk`（基于向量/相似度的再切分）或选用开源实现
- 向量库: `pymilvus`
- 多模态模型: 官方/第三方 `gem-Qwen2-VL` SDK 或 OpenAI/DashScope 兼容客户端
- OCR: Dots.OCR SDK 或 HTTP 客户端（`httpx`/`requests`）
- 图谱 & graphRAG: `langgraph` 或自定义 graph pipeline（可选 Neo4j/NetworkX）
- 图片处理: `Pillow`, `base64`
- 评估: `ragas`, `datasets`, `pydantic`

## 三、外部服务部署与对接

- **Dots.OCR 部署与封装**:
- 按官方文档使用 Docker/二进制或云服务启动 Dots.OCR 服务。
- 在后端实现 `DotsOcrClient`：
- `run_ocr(pdf_path) -> List[markdown_path]`
- 封装重试、超时、错误处理，将 OCR 结果统一保存为 `.md` 文件到指定目录。
- **Milvus 部署与建表**:
- 使用 Docker Compose 启动 Milvus（含 etcd, minio, standalone）。
- 定义集合结构（示例 `kg_chunks`）：
- `id`（auto / UUID）
- `doc_id`（所属 PDF）
- `page`（页码/段落）
- `chunk_id`（块编号）
- `modality`（"text"/"image"/"table" 等）
- `embedding`（Float 向量，dim = `gem-Qwen2-VL` 输出维度）
- `metadata`（JSON/多列：标题层级、路径、图片文件名等）
- 在代码中封装 `MilvusVectorStore`：写入、批量插入、相似度检索、按 `modality` 过滤。
- **gem-Qwen2-VL 模型服务**:
- 根据实际情况选择：
- 本地部署（Docker + GPU）
- 或云端 API（DashScope/其他兼容接口）。
- 封装 `GemQwenVLClient`：
- `embed_text(text: str) -> np.ndarray`
- `embed_image(img_path: str) -> np.ndarray`
- 保证文本与图片维度一致，并加上批量接口提高吞吐。
- **RAGas 环境**:
- 安装 `ragas`，确认与当前 Python 版本与 LLM 提供方兼容。
- 设计一个评估脚本/模块：接入当前 RAG pipeline，按 RAGas 需求返回 `question/context/answer/ground_truth`。

## 四、PDF 上传与 OCR → Markdown 流程

- **FastAPI 路由设计**:
- `POST /upload_pdfs`：接受多文件上传（`UploadFile` 列表），保存到 `data/pdfs/`。
- 上传成功后，为每个 PDF 创建一个“索引任务”（写入 DB/内存队列），异步触发 OCR 与后续处理。
- **后台任务/队列**:
- 使用 FastAPI `BackgroundTasks` 或 Celery/RQ 等队列组件：
- 任务 1：`run_ocr_for_pdf(pdf_path) -> [md_paths]`
- 任务 2：对每个 `md_path` 继续做 Markdown 解析与向量化
- **OCR 输出管理**:
- 统一把 OCR 结果保存为 Markdown 文件（`data/markdown/{doc_id}/page_xx.md`）。
- 建立 PDF 与 Markdown 列表的映射关系，记录到元数据表。

## 五、Markdown 解析与内容类型识别

- **Markdown 读取与预处理**:
- 打开单个 Markdown 文件，按行扫描，组合为逻辑块：
- 连续的文本/表格行
- 独立的图片 Markdown 标签行 `![]()`
- **内容类型解析规则**:
- **文本/表格块**:
- 通过检测 `|` +