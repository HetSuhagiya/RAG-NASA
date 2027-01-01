"""Rescore the stored development candidates without changing production search."""
import json
from math import isfinite
from statistics import mean, median
from time import perf_counter

from evaluate import DATA, ROOT, KS, score

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def main():
    from sentence_transformers import CrossEncoder

    questions = {q["id"]: q for q in json.loads((DATA / "golden_dataset.json").read_text())
                 if q["split"] == "dev"}
    runs = json.loads((DATA / "retrieval.json").read_text())
    assert [r["id"] for r in runs] == list(questions)
    chunks = json.loads((ROOT / "Data/processed/embeddings/chunks.json").read_text())
    texts = {c["chunk_id"]: c["text"] for c in chunks}
    model = CrossEncoder(MODEL, model_kwargs={"use_safetensors": True})
    output = []
    for run in runs:
        q = questions[run["id"]]
        candidates = run["ranked"]
        assert len(set(candidates)) == len(candidates) == 10
        start = perf_counter()
        scores = model.predict([(q["question"], texts[i]) for i in candidates],
                               show_progress_bar=False).tolist()
        assert len(scores) == 10 and all(map(isfinite, scores))
        order = sorted(range(10), key=scores.__getitem__, reverse=True)
        ranked = [candidates[i] for i in order]
        elapsed = round(1000 * (perf_counter() - start), 2)
        groups = [{ref["chunk_id"] for ref in group} for group in q["evidence"]]
        metrics = {k: score(groups, ranked, k) for k in KS}
        for k in KS:
            assert score(groups, candidates, k) == run["metrics"][str(k)]
        output.append(dict(id=q["id"], model=MODEL, rerank_ms=elapsed, ranked=ranked,
                           scores=[scores[i] for i in order], metrics=metrics))
    (DATA / "reranked.json").write_text(json.dumps(output, indent=2) + "\n")
    print(model.device, "median ms", median(r["rerank_ms"] for r in output))
    for k in KS:
        rows = [r["metrics"][k] for r in output if r["metrics"][k]]
        print(k, {key: round(mean(m[key] for m in rows), 4) for key in rows[0]})


if __name__ == "__main__":
    main()
