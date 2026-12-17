import logging
from typing import Literal
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

def grade_from_score(score: float) -> str:
    if score >= 85:
        return "отлично"
    if score >= 70:
        return "хорошо"
    if score >= 50:
        return "удовлетворительно"
    return "неудовлетворительно"


class CriterionResult(BaseModel):
    criterion: str = Field(description="Требование из задания")
    evidence: str = Field(description="Цитата из работы студента или 'отсутствует'")
    reasoning: str = Field(description="Почему такой балл: анализ ДО оценки")
    score: float = Field(ge=0, le=10)


class HomeworkReview(BaseModel):
    analysis: str = Field(description="Шаг 1: что требует задание, что выполнено, какие ошибки")
    criteria: list[CriterionResult]
    overall_score: float = Field(ge=0, le=100)
    grade: Literal["отлично", "хорошо", "удовлетворительно", "неудовлетворительно"]
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    estimated_effort_hours: float = Field(ge=0)
    plagiarism_risk: Literal["low", "medium", "high"]
    confidence: float = Field(ge=0, le=1, description="Уверенность модели в оценке")

    @model_validator(mode="after")
    def grade_matches_score(self):
        expected = grade_from_score(self.overall_score)
        if self.grade != expected:
            logger.warning(
                "grade auto-corrected: %s -> %s (score=%s)",
                self.grade, expected, self.overall_score,
            )
            self.grade = expected
        return self