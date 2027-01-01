# NASA retrieval evaluation

![Retrieval coverage and incomplete evidence by category](../Data/evaluation/coverage.svg)

Open [the interactive report](../Data/evaluation/report.html) locally to see the graphs, missed evidence and ten Qwen answers. It works offline. The report uses the current paragraph chunks and local Qdrant collection, with the existing BGE query encoder and prompt from Retrieval.

## Reproduce the development run

From the repository root, activate the Python 3.12 search environment with Qdrant installed and close other local database clients. Build the database first if necessary with `python VectorDB/create_vector_db.py`. The answer step requires the local `Retrieval/rag_pipeline.py`, Requests and Ollama serving `qwen3:8b`.

```bash
python Evaluation/evaluate.py
python Evaluation/evaluate.py --answers
python Evaluation/report.py
```

Commands replace [rankings](../Data/evaluation/retrieval.json), [sample answers](../Data/evaluation/answers.json) and [the report](../Data/evaluation/report.html) with its README graphs, respectively. Keep a copy before changing the pipeline. The answer step reuses the first five saved passages for eight selected answerable questions and two unsupported controls. It checks citation ranges only. Review claims against the cited text in [chunks.json](../Data/processed/embeddings/chunks.json).

## What the scores mean

The [question set](../Data/evaluation/golden_dataset.json) has 70 development and 30 held-out questions. Only development rows run. Ten unsupported development questions have no evidence labels and are excluded from ranking metrics. Do not tune with the test split.

Each required evidence group lists alternative passages. One matching chunk satisfies that group. At each cutoff, hit means any group matched, complete means every group matched, and recall is the mean fraction of groups matched per question. Reciprocal rank uses the first matching position, or zero when no labelled passage appears by the cutoff. All four cutoffs reuse one top-10 search per question. Latency includes query encoding and search, excluding model startup.

These are initial author-labelled references. Source anchors locate text on the PDF page. They are not necessarily the full answer. Some equivalent sources were added after reviewing development misses. Other relevant passages may remain unlabelled. Recheck labels against the source PDFs before using scores as release criteria. If chunk boundaries change, remap the evidence using document, page and anchor before comparing runs.
