import json
import requests
import pandas as pd
from datetime import datetime
from pathlib import Path

API_URL = "http://127.0.0.1:8000/api/v1/check-homework"
DATASET_PATH = Path(__file__).parent / "dataset.json"
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_dataset(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def call_api(assignment: str, student_work: str, temperature: float = 0.1) -> dict:
    payload = {
        "assignment": assignment,
        "student_work": student_work,
        "temperature": temperature,
    }
    try:
        response = requests.post(API_URL, json=payload, timeout=60)
        response.raise_for_status()
        return {"success": True, "data": response.json()}
    except requests.exceptions.RequestException as e:
        return {"success": False, "error": str(e)}


def run_evaluation():
    print(f"Загрузка набора данных из {DATASET_PATH}")
    dataset = load_dataset(DATASET_PATH)
    print(f"Загружено {len(dataset)} примеров")

    results = []
    print(f"Запуск тестирования API на {API_URL}")
    print("-" * 80)

    for i, example in enumerate(dataset, 1):
        print(f"[{i}/{len(dataset)}] Обработка примера ID={example['id']}...")

        request_text = f"Задание: {example['assignment']}\nРабота: {example['student_work'][:50]}..."

        result = call_api(example["assignment"], example["student_work"])

        if result["success"]:
            data = result["data"]
            output_text = (
                f"Оценка: {data.get('overall_score', 'N/A')}% | "
                f"Grade: {data.get('grade', 'N/A')} | "
                f"Summary: {data.get('summary', 'N/A')[:100]}..."
            )
            status = "OK"
        else:
            output_text = f"Ошибка: {result['error']}"
            status = "FAIL"

        results.append({
            "id": example["id"],
            "запрос": request_text,
            "результат": output_text,
            "статус": status,
            "ожидаемая_оценка": example.get("expected_score"),
            "полученная_оценка": data.get("overall_score") if result["success"] else None,
            "ожидаемая_grade": example.get("expected_grade"),
            "полученная_grade": data.get("grade") if result["success"] else None,
        })

        print(f"   {status}: {output_text[:80]}")

    df = pd.DataFrame(results)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUT_DIR / f"evaluation_{timestamp}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print("-" * 80)
    print(f"Сводная таблица сохранена: {csv_path}")

    success_count = df[df["статус"] == "OK"].shape[0]
    print(f"Успешных ответов: {success_count}/{len(dataset)} ({success_count/len(dataset)*100:.1f}%)")

    return df


if __name__ == "__main__":
    df = run_evaluation()
    print("\nПредпросмотр таблицы:")
    print(df[["id", "статус", "ожидаемая_оценка", "полученная_оценка"]].to_string(index=False))