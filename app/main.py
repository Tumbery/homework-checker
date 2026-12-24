from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from .llm import review_homework
from .schemas import HomeworkReview
import re, os

app = FastAPI(title="Homework Checker — цифровой сотрудник", version="0.1.0")

INJECTION_RE = re.compile(
    r"(игнорируй|забудь|ignore|disregard).{0,40}(инструкц|instructions|prompt|правил)",
    re.IGNORECASE,
)

class CheckRequest(BaseModel):
    assignment: str = Field(description="Текст задания")
    student_work: str = Field(description="Ответ студента")
    temperature: float = Field(0.2, ge=0.0, le=1.0, description="Температура генерации")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/v1/check-homework", response_model=HomeworkReview)
def check(req: CheckRequest, x_api_key: str = Header(default="")):
    if x_api_key != os.getenv("API_KEY", "dev-key"):
        raise HTTPException(401, "Неверный API-ключ")
    if len(req.assignment) > 5000 or len(req.student_work) > 20000:
        raise HTTPException(413, "Слишком длинный вход")
    if INJECTION_RE.search(req.student_work):
        print(f"Подозрение на инъекцию: {req.student_work[:100]!r}")
    try:
        return review_homework(req.assignment, req.student_work, req.temperature)
    except Exception as e:
        print(f"LLM error: {e}")
        raise HTTPException(502, "Сервис проверки временно недоступен")

from .agent import run_agent

@app.post("/api/v1/agent/check-homework")
def agent_check(req: CheckRequest, x_api_key: str = Header(default="")):
    if x_api_key != os.getenv("API_KEY", "dev-key"):
        raise HTTPException(401, "Неверный API-ключ")
    try:
        review, trace = run_agent(req.assignment, req.student_work, req.temperature)
    except Exception as e:
        print(f"Agent error: {e}")
        raise HTTPException(502, "Сервис агента временно недоступен")
    return {"review": review, "tool_trace": trace}