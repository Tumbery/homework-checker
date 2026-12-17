import os
import json
import time
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv

from .schemas import HomeworkReview
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .retriever import Retriever

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "not-needed"),
)

MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

AUDIT_LOG = Path(__file__).parent.parent / "audit.jsonl"
retriever = Retriever()


def _strictify(schema: dict) -> dict:
    if "properties" in schema:
        schema["required"] = list(schema["properties"].keys())
        schema["additionalProperties"] = False
        for v in schema["properties"].values():
            _strictify(v)
    if "items" in schema:
        _strictify(schema["items"])
    return schema


def _strip_markdown(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("\n", 1)
        raw = parts[1] if len(parts) > 1 else ""
        if raw.endswith("```"):
            raw = raw[:-3]
    return raw.strip()


def _audit(assignment, student_work, raw, temperature, retrieved, ok,
           grade_corrected=False, error=None):
    record = {
        "ts": time.time(),
        "model": MODEL,
        "provider": PROVIDER,
        "temperature": temperature,
        "assignment": assignment[:200],
        "student_work": student_work[:500],
        "retrieved": retrieved,
        "grade_corrected": grade_corrected,
        "raw_response": raw,
        "valid": ok,
        "error": error,
    }
    with AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def review_homework(assignment: str, student_work: str, temperature: float) -> HomeworkReview:
    schema = HomeworkReview.model_json_schema()
    for d in schema.get("$defs", {}).values():
        _strictify(d)
    schema = _strictify(schema)

    refs = retriever.search(assignment, k=3)
    retrieved_ids = [r["id"] for r in refs]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(assignment, student_work, schema, references=refs)},
    ]

    kwargs = dict(model=MODEL, temperature=temperature, messages=messages)
    if PROVIDER == "ollama":
        kwargs["response_format"] = {"type": "json_object"}
    else:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "homework_review", "schema": schema, "strict": True},
        }

    resp = client.chat.completions.create(**kwargs)
    raw = _strip_markdown(resp.choices[0].message.content or "")

    try:
        data = json.loads(raw)
        original_grade = data.get("grade")
        review = HomeworkReview.model_validate(data)
    except Exception as e:
        _audit(assignment, student_work, raw, temperature, retrieved_ids, ok=False, error=str(e))
        raise

    _audit(assignment, student_work, raw, temperature, retrieved_ids,
           ok=True, grade_corrected=(original_grade != review.grade))
    return review