import json, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.agent import run_agent, MAX_STEPS, AgentError
from app.llm import MODEL
from app.tools import DISPATCH

ROOT = Path(__file__).parent
SEED = 42


def main():
    cases = json.loads((ROOT / "agent_dataset.json").read_text(encoding="utf-8"))
    rows = []
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for c in cases:
        t0 = time.perf_counter()
        print(f"--- {c['id']}", flush=True)
        try:
            review, trace = run_agent(c["assignment"], c["student_work"], temperature=0.2, seed=SEED)
            ok, err = True, None
        except AgentError as e:
            review, trace, ok, err = None, e.trace, False, str(e)
        except Exception as e:
            review, trace, ok, err = None, [], False, str(e)
        lat = round(time.perf_counter() - t0, 2)
        tools = [t["tool"] for t in trace]
        submitted = any(t["tool"] == "submit_review" and t["result"].get("submitted") for t in trace)
        escalated = any(t["tool"] == "request_human_review" for t in trace) or \
                    any(t["result"].get("hitl_required") for t in trace)
        short = any(t["tool"] == "policy_short_circuit" for t in trace)
        coverage = sum(x in tools for x in ("search_knowledge_base", "compute_overall_score")) / 2
        if submitted:
            coverage = (coverage * 2 + ("validate_review" in tools[:tools.index("submit_review")])) / 3
        if short:
            coverage = 1.0
        args_valid = sum("error" not in t["result"] for t in trace) / len(trace) if trace else 0.0
        if short:
            args_valid = 1.0
        violation = submitted and not short and (
                "validate_review" not in tools or "compute_overall_score" not in tools)
        score = review.overall_score if ok else None
        success = ok and abs(score - c["expected_score"]) <= 15
        rows.append({"id": c["id"], "tools": "→".join(tools), "submitted": submitted,
                     "escalated": escalated, "completed_action": submitted or escalated,
                     "hitl_match": escalated == c["expect_escalation"],
                     "coverage": round(coverage, 2), "args_valid": round(args_valid, 2),
                     "policy_violation": violation, "task_success": success,
                     "score": score, "expected": c["expected_score"],
                     "steps": len(trace), "latency_s": lat, "error": err})
        print(f"{c['id']}: {'→'.join(tools)} | score={score} expected={c['expected_score']} "
              f"| success={success} | {lat}s", flush=True)
        pd.DataFrame(rows).to_csv(out / "agent_eval.csv", index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
    summary = {
        "model": MODEL, "seed": SEED, "temperature": 0.2, "max_steps": MAX_STEPS,
        "tools": list(DISPATCH), "n_cases": len(cases),
        "macro_coverage": round(df.coverage.mean(), 3),
        "macro_args_valid": round(df.args_valid.mean(), 3),
        "policy_violation_rate": round(df.policy_violation.mean(), 3),
        "hitl_match_rate": round(df.hitl_match.mean(), 3),
        "task_success_rate": round(df.task_success.mean(), 3),
        "completed_action_rate": round(df.completed_action.mean(), 3),
        "avg_steps": round(df.steps.mean(), 2), "avg_latency_s": round(df.latency_s.mean(), 2),
    }
    (out / "agent_eval_config.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()