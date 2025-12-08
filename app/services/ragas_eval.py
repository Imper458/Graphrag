"""
RAGas 评估封装。

为简化依赖，这里用占位实现：如果安装并配置了 RAGas，可替换为真实评估逻辑。
"""

from __future__ import annotations

from typing import Any, Dict, List

from loguru import logger

from app.models.schemas import RAGSample


def evaluate_rag(samples: List[RAGSample]) -> Dict[str, Any]:
    """
    占位评估：目前只返回样本数量与一个固定得分，方便打通接口。
    如需真实评估，可在这里集成 ragas 的评估 pipeline。
    """
    if not samples:
        return {"metrics": {}, "details": []}

    logger.info(f"RAGas 占位评估，共 {len(samples)} 条样本")

    details: List[Dict[str, Any]] = []
    for s in samples:
        details.append(
            {
                "question": s.question,
                "answer": s.answer,
                "ground_truth": s.ground_truth,
                "score_faithfulness": 0.8,
                "score_context_relevance": 0.8,
                "score_answer_relevance": 0.8,
            }
        )

    metrics = {
        "faithfulness": 0.8,
        "context_relevance": 0.8,
        "answer_relevance": 0.8,
    }
    return {"metrics": metrics, "details": details}


