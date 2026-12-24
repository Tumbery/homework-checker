import json
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError

from .retriever import Retriever
from .schemas import HomeworkReview, grade_from_score

_retriever = Retriever()
ROOT = Path(__file__).parent.parent
HITL_QUEUE = ROOT / "human_review_queue.jsonl"
REVIEWS_STORE = ROOT / "reviews.jsonl"


class SearchKBArgs(BaseModel):
    query: str
    k: int = Field(3, ge=1, le=5)


class ComputeScoreArgs(BaseModel):
    scores: list[float] = Field(description="Баллы по критериям, каждый 0-10")


class ReviewArgs(BaseModel):
    review: dict


class HumanReviewArgs(BaseModel):
    reason: str
    review: dict | None = None


def search_knowledge_base(query: str, k: int = 3) -> dict:
    hits = _retriever.search(query, k=k)
    return {"chunks": [{"id": h["id"], "text": h["text"]} for h in hits]}


def compute_overall_score(scores: list[float]) -> dict:
    if not scores:
        return {"error": "пустой список баллов"}
    overall = round(sum(scores) / len(scores) * 10, 1)
    return {"overall_score": overall, "grade": grade_from_score(overall)}


def validate_review(review: dict) -> dict:
    try:
        HomeworkReview.model_validate(review)
        return {"valid": True, "errors": []}
    except ValidationError as e:
        return {"valid": False, "errors": [err["msg"] for err in e.errors()]}


def submit_review(review: dict) -> dict:
    check = validate_review(review)
    if not check["valid"]:
        return {"submitted": False, "reason": "не прошло валидацию", "errors": check["errors"]}
    r = HomeworkReview.model_validate(review)
    if r.confidence < 0.6 or r.plagiarism_risk == "high":
        return {"submitted": False, "hitl_required": True,
                "reason": "policy: низкая уверенность или высокий риск плагиата"}
    with REVIEWS_STORE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(review, ensure_ascii=False) + "\n")
    return {"submitted": True}


def request_human_review(reason: str, review: dict | None = None) -> dict:
    with HITL_QUEUE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"reason": reason, "review": review}, ensure_ascii=False) + "\n")
    return {"queued": True}


DISPATCH = {
    "search_knowledge_base": (SearchKBArgs, search_knowledge_base),
    "compute_overall_score": (ComputeScoreArgs, compute_overall_score),
    "validate_review": (ReviewArgs, validate_review),
    "submit_review": (ReviewArgs, submit_review),
    "request_human_review": (HumanReviewArgs, request_human_review),
}

_DESCRIPTIONS = {
    "search_knowledge_base": "Найти рубрику/эталон в базе знаний. Вызывать ДО оценивания.",
    "compute_overall_score": "Детерминированно вычислить итоговый балл и grade по баллам критериев.",
    "validate_review": "Проверить JSON review по Pydantic-схеме до отправки.",
    "submit_review": "Отправить проверенный review. Откажет без валидации или при HITL-условиях.",
    "request_human_review": "Передать спорный случай человеку (очередь ревью).",
}

TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": _DESCRIPTIONS[name],
        "parameters": model.model_json_schema(),
    }}
    for name, (model, _fn) in DISPATCH.items()
]