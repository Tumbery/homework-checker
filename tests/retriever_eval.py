import json, sys
from pathlib import Path
from importlib.metadata import version
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.retriever import Retriever, chunk_text

K = 3
ROOT = Path(__file__).parent


def main():
    retriever = Retriever()
    data = json.loads((ROOT / "retriever_dataset.json").read_text(encoding="utf-8"))
    rows, recalls, precs, rrs = [], [], [], []
    empty_ok = empty_total = 0

    for ex in data:
        res = retriever.search(ex["query"], k=K)
        sources = list(dict.fromkeys(r["source"] for r in res))[:K]
        rel = ex["relevant"]
        if not rel:
            empty_total += 1
            ok = not sources
            empty_ok += ok
            rows.append({"query": ex["query"], "retrieved": ";".join(sources),
                         "recall@3": None, "precision@3": None, "mrr": None, "no_answer_ok": ok})
            continue
        rec = len(set(sources) & set(rel)) / len(rel)
        prec = sum(s in rel for s in sources) / len(sources) if sources else 0.0
        rr = next((1 / i for i, s in enumerate(sources, 1) if s in rel), 0.0)
        recalls.append(rec); precs.append(prec); rrs.append(rr)
        rows.append({"query": ex["query"], "retrieved": ";".join(sources),
                     "recall@3": rec, "precision@3": prec, "mrr": rr, "no_answer_ok": None})

    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    summary = {
        "k": K, "macro_recall@3": mean(recalls), "macro_precision@3": mean(precs),
        "macro_mrr": mean(rrs),
        "no_answer_accuracy": round(empty_ok / empty_total, 3) if empty_total else None,
        "kb_chunks": len(retriever.docs),
        "rank_bm25_version": version("rank_bm25"),
        "chunk_max_chars": 700,
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "retriever_eval.csv", index=False, encoding="utf-8-sig")
    (out / "retriever_eval_config.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()