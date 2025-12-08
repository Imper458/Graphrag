from typing import List, Optional, Any
from pydantic import BaseModel


class UploadPDFResponse(BaseModel):
    task_id: str
    pdf_files: List[str]
    md_files: List[str]


class QueryRequest(BaseModel):
    query_text: str
    top_k: int = 5
    use_graph_rag: bool = True


class RetrievedContext(BaseModel):
    id: str
    modality: str
    score: float
    content: str
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    answer: str
    contexts: List[RetrievedContext]
    graph_nodes: Optional[List[dict[str, Any]]] = None


class RAGSample(BaseModel):
    question: str
    ground_truth: str
    retrieved_contexts: List[str]
    answer: str


class RAGasEvalRequest(BaseModel):
    samples: List[RAGSample]


class RAGasEvalResult(BaseModel):
    metrics: dict[str, float]
    details: Optional[List[dict[str, Any]]] = None


