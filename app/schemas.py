from typing import Literal
from pydantic import BaseModel, Field, model_validator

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
        s = self.overall_score
        expected = ("отлично" if s >= 85 else "хорошо" if s >= 70
                    else "удовлетворительно" if s >= 50 else "неудовлетворительно")
        if self.grade != expected:
            raise ValueError(f"grade '{self.grade}' не соответствует score={s} (ожидалось '{expected}')")
        return self