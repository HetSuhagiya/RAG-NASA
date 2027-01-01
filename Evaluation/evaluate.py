"""Evaluate development questions only. Run from the project root as a module."""
import argparse
import json
import re
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data/evaluation"
sys.path.insert(0, str(ROOT / "Retrieval"))
KS = (1, 3, 5, 10)


def score(groups, ranked, k):
    """Each group is one required piece of evidence with alternative sources."""
    if not groups:
        return None
    ranks = [next((i for i, cid in enumerate(ranked[:k], 1) if cid in group), 0)
             for group in groups]
    found = [r for r in ranks if r]
    return dict(hit=int(bool(found)), recall=len(found) / len(groups),
                complete=int(all(ranks)), rr=1 / min(found) if found else 0)


def retrieve(rows):
    from qdrant_search import COLLECTION_NAME, DATABASE_DIR, QdrantClient, semantic_search

    chunks = json.loads((ROOT / "Data/processed/embeddings/chunks.json").read_text())
    corpus = {c["chunk_id"]: c for c in chunks}
    client = QdrantClient(path=str(DATABASE_DIR))
    try:
        assert client.count(COLLECTION_NAME, exact=True).count == len(corpus) == len(chunks)
        output = []
        for row in rows:
            groups = []
            for group in row["evidence"]:
                for ref in group:
                    chunk = corpus[ref["chunk_id"]]
                    assert (chunk["document_name"], chunk["page_number"]) == (ref["document"], ref["page"])
                    assert ref["anchor"] in " ".join(chunk["text"].split())
                groups.append({ref["chunk_id"] for ref in group})
            start = perf_counter()
            results = semantic_search(client, row["question"], top_k=max(KS))
            elapsed = round(1000 * (perf_counter() - start), 2)
            ranked = [r["chunk_id"] for r in results]
            assert len(set(ranked)) == len(results) == max(KS)
            assert all(r["text"] == corpus[r["chunk_id"]]["text"] for r in results)
            output.append(dict(id=row["id"], latency_ms=elapsed, ranked=ranked,
                               scores=[round(r["score"], 6) for r in results],
                               metrics={k: score(groups, ranked, k) for k in KS}))
    finally:
        client.close()
    (DATA / "retrieval.json").write_text(json.dumps(output, indent=2) + "\n")


def generate(rows, compare=False, reranked=False):
    from rag_pipeline import build_context, build_prompt, generate_answer, TOP_K, LLM_MODEL

    chunks = json.loads((ROOT / "Data/processed/embeddings/chunks.json").read_text())
    corpus = {c["chunk_id"]: c for c in chunks}
    rankings = DATA / ("reranked.json" if reranked else "retrieval.json")
    runs = {r["id"]: r for r in json.loads(rankings.read_text())}
    target = DATA / ("comparison.json" if compare else "answers.json")
    if reranked:
        target = DATA / "reranked_answers.json"
    output = []
    for row in rows:
        if not (compare or reranked) and row["id"] not in {"Q001", "Q004", "Q008", "Q030", "Q033", "Q065", "Q066", "Q067", "Q086", "Q087"}:
            continue
        ids = runs[row["id"]]["ranked"][:TOP_K]
        contexts = {"retrieved": ids}
        if compare:
            # One labelled passage per required fact. Unsupported controls get no evidence.
            contexts["gold"] = list(dict.fromkeys(g[0]["chunk_id"] for g in row["evidence"]))
        for context, ids in contexts.items():
            results = [dict(corpus[i], document=corpus[i]["document_name"], page=corpus[i]["page_number"]) for i in ids]
            start = perf_counter()
            answer = generate_answer(build_prompt(row["question"], build_context(results)))
            citations = sorted(set(map(int, re.findall(r"\[S(\d+)\]", answer))))
            output.append(dict(id=row["id"], model=LLM_MODEL, question=row["question"], sources=ids,
                               answer=answer, citations=citations,
                               invalid_ids=[i for i in citations if not 1 <= i <= len(ids)],
                               generation_seconds=round(perf_counter() - start, 2)))
            if compare:
                output[-1]["context"] = context
            target.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(row["id"], context, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reranked", action="store_true", help="Generate all development answers from reranked passages")
    mode.add_argument("--compare", action="store_true", help="Compare top-five and labelled passages on all development questions")
    mode.add_argument("--answers", action="store_true", help="Use stored rankings for ten Ollama checks")
    args = parser.parse_args()
    dataset = json.loads((DATA / "golden_dataset.json").read_text())
    assert len({r["id"] for r in dataset}) == len(dataset)
    dev = [r for r in dataset if r["split"] == "dev"]
    if args.answers or args.compare or args.reranked:
        generate(dev, args.compare, args.reranked)
    else:
        retrieve(dev)
