# RAG-NASA

Search NASA press kits about the Perseverance rover and Ingenuity helicopter by asking a question in plain English. Choose [NumPy](#search-with-numpy) for a quick search or [Qdrant](#search-with-local-qdrant) for a persistent local vector database. Both return five passages with their PDF filename, page number and section.

**3 press kits · 168 PDF pages · 162 searchable pages · 380 passages**

For a written answer with inline citations, [run the local RAG pipeline](#generate-a-cited-answer). It sends the five highest-ranked Qdrant passages to Qwen3 8B through Ollama. The [Mars images and scientific tables](#explore-the-data) have been collected and validated separately. Search currently covers PDF text only.

[Run a search](#run-a-search) · [Generate an answer](#generate-a-cited-answer) · [Evaluation results](#evaluation-results) · [What went wrong](#what-went-wrong-and-how-we-responded) · [Understand the results](#understand-the-results) · [Explore the data](#explore-the-data) · [Rebuild the pipeline](#rebuild-the-pipeline) · [Troubleshooting](#troubleshooting)

## Run a search

The repository includes [precomputed embeddings](Data/processed/embeddings/), so you can search without processing the PDFs again. Both options use Python 3.12 and the same BGE model. Run commands from the repository root.

| Search method | Best for | Where passages come from | Query encoding device |
| --- | --- | --- | --- |
| [NumPy](Retrieval/semantic_search.py) | Trying a question immediately | Saved NumPy array and JSON metadata | Apple MPS, then CUDA, then CPU |
| [Local Qdrant](Retrieval/qdrant_search.py) | Searching a persistent collection with text and metadata stored alongside each vector | `document_chunks` in `Data/qdrant/` | Apple MPS, then CPU |

> You can [inspect the saved vectors](#trace-a-vector-to-its-source) using NumPy alone, without downloading the search model.

If you need a copy of the repository, start here. Skip this step if you already have the project open.

```bash
git clone https://github.com/HetSuhagiya/RAG-NASA.git
cd RAG-NASA
```

### 1. Set up the search environment

Choose the commands for your platform. Both search methods use [requirements-search.txt](requirements-search.txt). The Qdrant client is installed separately in step 2.

macOS or Linux:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements-search.txt
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements-search.txt
```

### 2. Choose a search method

Keep `.venv312` active. The following commands work in either shell. On the first search, the script downloads `BAAI/bge-large-en-v1.5` unless the model is already cached. The model turns each question into a vector that can be compared with the saved passages.

#### Search with NumPy

For the quickest start, run the [NumPy search script](Retrieval/semantic_search.py). It reads the saved files directly.

```bash
python Retrieval/semantic_search.py
```

#### Search with local Qdrant

Install the client and build the collection once. The database runs locally without Docker, a separate server or a Qdrant API key.

```bash
python -m pip install qdrant-client==1.21.0
python VectorDB/create_vector_db.py
```

The [database builder](VectorDB/create_vector_db.py) reads the existing embeddings and stores them in `Data/qdrant/`. It checks vector dimensions, finite values and unique chunk IDs before writing. For the included snapshot, expect **380 stored points** and a top similarity score of **1.000000** when the builder searches for its first vector.

Once you see `Database validation successful.`, start the [Qdrant search script](Retrieval/qdrant_search.py). On later runs, you only need this command after activating the environment.

```bash
python Retrieval/qdrant_search.py
```

### 3. Ask a question

At the prompt, type a question and press Enter. You can ask follow-up questions without reloading the model. Each question is searched independently. Type `exit` to quit.

```text
Enter your question: How does Ingenuity fly in the thin Martian atmosphere?
```

## Generate a cited answer

First [set up Python 3.12](#1-set-up-the-search-environment) and [build the Qdrant collection](#search-with-local-qdrant). Close the search prompt with `exit` to release the local database. With Ollama running locally and `.venv312` active, run the following commands. You only need to pull the model once.

```bash
ollama pull qwen3:8b
python -m pip install requests
python Retrieval/rag_pipeline.py
```

Ask a question such as `How much oxygen was MOXIE designed to produce per hour?` The [RAG pipeline](Retrieval/rag_pipeline.py) sends the question and five passages to `http://localhost:11434/api/chat`. It asks Qwen to cite evidence using labels such as `[S1]` and to decline questions when the evidence is insufficient.

The source list maps each citation to a PDF and page. The script flags out-of-range citation numbers. Check the passage itself to verify that it supports the claim.

## Evaluation results

**We kept Qdrant’s original five passages as the default.** Reranking put a relevant passage first more often, but fewer answers included every requested fact. The reranker runs only in [the evaluation script](Evaluation/rerank.py).

The [evaluation set](Data/evaluation/golden_dataset.json) contains 100 questions. We used 60 answerable questions to measure retrieval and answer quality, plus 10 unsupported questions to check when Qwen declines to answer. The remaining 30 questions are reserved for a later test.

### How we tested the pipeline

We kept the Qwen3 8B model and prompt fixed and changed which passages it received. The reference answers stayed out of the prompt.

| Evidence supplied to Qwen | Answers with all requested facts | Answers citing every labelled evidence group |
| --- | ---: | ---: |
| **Default** · Five passages ranked by Qdrant | **47/60 (78.3%)** | 37/60 (61.7%) |
| **Reranked** · Five selected from the same ten candidates by a [MiniLM cross-encoder](Evaluation/rerank.py) | 41/60 (68.3%) | 36/60 (60.0%) |
| **Reference** · One preselected passage per required evidence group | 56/60 (93.3%) | 54/60 (90.0%) |

The answer counts come from an assistant review of the requested facts, units and timing in one development run. The citation counts measure whether cited passage IDs matched the labels. A matching ID alone cannot establish that a passage supports a claim. Some equivalent passages may be missing from the labels.

Both search methods in this experiment declined all ten unsupported questions. Qwen also declined all ten when supplied with no passages, an easier check. The two false-premise questions were **answerable** because the documents contained enough evidence to correct the premise.

### Why a better first result did not settle the decision

| Retrieval check | Original ranking | Reranked |
| --- | ---: | ---: |
| First passage matched a labelled source | 39/60 | 44/60 |
| Top five included at least one labelled source | 54/60 | 55/60 |
| Top five covered every required evidence group | 50/60 | 49/60 |
| Average share of required evidence groups found in the top five | 86.7% | 86.7% |

At five passages, reranking recovered complete evidence for three questions and lost it for four others. A question asking for two facts can lose its second source even when the first result improves. Reranking also added a median **20.6 ms** per question on Apple MPS, excluding model loading and the initial search.

![Original Qdrant ranking. Complete evidence coverage rose from 51.7% at one passage to 88.3% at ten. Four of twelve multi-part questions lacked complete evidence at five.](Data/evaluation/coverage.svg)

The graph shows the original Qdrant ranking. Increasing the cutoff from five to ten recovered complete evidence for three more questions. We have not tested whether giving Qwen all ten passages improves the answers.

## What went wrong and how we responded

### Missing evidence led to incomplete answers

**Peak rover power (Q019).** Qwen declined to give a figure because the original five passages missed the peak demand. Reranking moved [the relevant passage on page 38](Data/raw/pdf/mars_2020_launch_press_kit.pdf#page=38) into first place, and Qwen correctly answered **900 W**. This fixed the individual example in the experiment.

**Helicopter charging (Q066).** The comparison needed two passages from the Ingenuity kit, one about [charging during cruise](Data/raw/pdf/45586_ingenuity_landing_press_kit.pdf#page=18) and another about [daily solar charging on Mars](Data/raw/pdf/45586_ingenuity_landing_press_kit.pdf#page=28). Reranking lost complete coverage and Qwen declined. The original ranking preserved both facts. This is one reason we kept it as the default.

### The right source was present, but the answer was wrong

**Flight test schedule (Q041).** The [first passage](Data/raw/pdf/45586_ingenuity_landing_press_kit.pdf#page=22) explicitly says each test block lasts three sols. Qwen declined with five passages and answered correctly with that passage alone, although it omitted the citation. A shorter context helped in this example. We still need a controlled comparison at different passage counts.

**Controlled flight milestone (Q050).** Qwen cited [page 9 of the launch kit](Data/raw/pdf/mars_2020_launch_press_kit.pdf#page=9) but confused the 2016 controlled flight demonstration with the January 2018 full-function test. Both events appear in the same passage. The citation ID passed validation. Reviewing the claim alongside its source exposed the error. The paired report now lets readers expand the cited passages for this check.

**False premises (Q035 and Q046).** Qwen declined questions about joystick control and petrol refills even with evidence describing [autonomous flight](Data/raw/pdf/45586_ingenuity_landing_press_kit.pdf#page=16) and [solar-charged batteries](Data/raw/pdf/45586_ingenuity_landing_press_kit.pdf#page=28). The desired response corrects the assumption. This remains open. A future prompt test should distinguish a contradicted premise from a question the documents cannot answer.

### The benchmark itself was ambiguous

**Touchdown time (Q012).** The question did not specify a press kit. The [launch kit](Data/raw/pdf/mars_2020_launch_press_kit.pdf#page=28) estimated 3:45 p.m. local solar time, while the [landing kit](Data/raw/pdf/45585_mars_2020_landing_press_kit.pdf#page=24) gave 3:53 p.m. The reranked answer cited the earlier estimate correctly. We retained the original scoring for comparability and recorded the alternative. Accepting either estimate raises the reranked result from 41 to 42 of 60. Specify the edition before reusing this question for model selection.

### Inspect the evidence

- [Evaluation guide](Evaluation/README.md) explains how to reproduce the runs and regenerate the Matplotlib graphs.
- [Original answer review](Data/evaluation/review.md) and [reranking review](Data/evaluation/reranking.md) list the questions that changed and the grading decisions.
- Open the [retrieval report](Data/evaluation/report.html), [retrieved versus reference comparison](Data/evaluation/comparison.html) or [original versus reranked comparison](Data/evaluation/reranking.html) locally to inspect individual results.

## Understand the results

In a local test on Apple MPS, both search methods returned the same five passages in the same order for each question below. Each link opens the source PDF. Use the listed page number if your viewer opens the cover.

| Question | Highest-ranked passage | What to look for |
| --- | --- | --- |
| How does Ingenuity fly in the thin Martian atmosphere? | [Ingenuity landing press kit, p. 4](Data/raw/pdf/45586_ingenuity_landing_press_kit.pdf#page=4) | The helicopter's low mass and large, fast-spinning rotor blades |
| Where did Perseverance land? | [Perseverance landing press kit, p. 63](Data/raw/pdf/45585_mars_2020_landing_press_kit.pdf#page=63) | Jezero Crater and its location within Isidis Planitia |

The first NumPy result for the Ingenuity question began with this metadata.

```text
RANK: 1
Similarity: 0.8301
Document: 45586_ingenuity_landing_press_kit.pdf
Page: 4
Chunk ID: 45586_ingenuity_landing_press_kit_p4_c2
Section: Introduction > 7 Things to Know About Ingenuity
Tokens: 188
```

- **Similarity** measures how closely the passage matches the question. The score ranks matches and does not estimate the probability that an answer is correct. The script always returns the nearest passages, even for an unrelated question.
- **Document and page** identify the source. Page numbers start at 1 and include the cover. The suffix `p4_c2` means the second passage on PDF page 4.
- **Section and tokens** show where the passage belongs and how long it is. NumPy displays the MiniLM chunking count. Qdrant displays the BGE embedding count.

These press kits describe the missions at the time of publication. For example, the landing kit describes Jezero Crater as the planned landing site. Use the source wording when distinguishing plans from later outcomes.

### How ranking works

Both scripts add the same retrieval instruction to the question, encode it with the model named in [embedding_config.json](Data/processed/embeddings/embedding_config.json) and normalise the query vector.

- **NumPy** computes a dot product with all 380 stored vectors. Because the vectors have unit length, these scores equal cosine similarity.
- **Qdrant** queries the `document_chunks` collection using cosine similarity. It returns the score and the stored passage metadata, including the text and source page.

Change `TOP_K` in the search script you use to adjust the result count. Both scripts report query encoding and search time separately. Qdrant also prints their sum, which excludes model loading.

## Explore the data

| Collection | Included in this snapshot | Source or download script |
| --- | --- | --- |
| [Mars images](Data/raw/images/) | 100 JPEGs with NASA IDs, descriptions and source URLs in [image_metadata.csv](Data/raw/images/image_metadata.csv) | [NASA Image and Video Library](Ingestion/download_images.py) |
| [Exoplanets](Data/raw/csv/exoplanet_composite.csv) | 6,488 planets from the `pscomppars` table | [NASA Exoplanet Archive](Ingestion/download_csv.py) |
| [Planetary facts](Data/raw/csv/planetary_table_1.csv) | Measurements for 10 solar system bodies | [NASA Planetary Fact Sheet](Ingestion/download_planetary_data.py) |
| [Curiosity weather](Data/raw/csv/curiosity_weather.csv) | 4,745 observations with [field descriptions](Data/raw/csv/curiosity_weather_metadata.json) | [Curiosity weather feed](Ingestion/download_curosity_weather.py) |
| [InSight weather](Data/raw/csv/mars_weather.csv) | 7 Martian days of temperature, pressure and wind data | [InSight Weather API](Ingestion/download_mars_weather.py) |
| [Mission press kits](Data/raw/pdf/) | 3 PDFs covering Perseverance and Ingenuity, 168 pages total | [PDF extraction script](Processing/extract_pdf.py) |

## Rebuild the pipeline

Skip this section if you only want to search. Rebuilding replaces the corresponding JSON, text and NumPy outputs. The processing scripts leave the raw inputs unchanged.

The project has two paths through the PDFs.

| Goal | Steps |
| --- | --- |
| Rebuild the passages used in search | [PDF layout and paragraphs](#build-passages-from-pdf-layout) → [text embeddings](#generate-text-embeddings) → [semantic search](#run-a-search) |
| Inspect plain-text extraction or compare chunking strategies | [Extract and clean pages](#validate-the-data-and-clean-pdf-text) → [fixed-size chunks](#compare-with-fixed-size-chunks) |

Use a separate environment with [requirements-processing.txt](requirements-processing.txt) for ingestion and PDF processing. These versions were tested with Python 3.9.6. Run the following from the repository root in a new shell. The first use of the MiniLM tokenizer requires internet access unless it is cached.

macOS or Linux:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-processing.txt
```

Windows PowerShell:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-processing.txt
```

## Validate the data and clean PDF text

Run the validator to check all three data types. The remaining scripts extract and compare PDF text. The included snapshot has zero unexpected word changes across all three documents.

```bash
python Ingestion/validate_data.py
python Processing/extract_pdf.py
python Processing/extraction_validation.py
python Processing/inspect_extraction.py
python Processing/clean_text.py
python Processing/validate_cleaning.py
```

| Step | What to look for |
| --- | --- |
| [Validate raw data](Ingestion/validate_data.py) | Open [validation_report.json](Data/validation_report.json) for image and PDF issues, missing CSV values, duplicate IDs, date errors and selected unit checks. |
| [Extract pages](Processing/extract_pdf.py) | PyMuPDF writes one JSON file per document to [Data/processed/pdf/](Data/processed/pdf/). It reads embedded text without OCR. |
| [Check extraction](Processing/extraction_validation.py) and [inspect samples](Processing/inspect_extraction.py) | Review console output for empty or short pages, broken words, repeated text and sample passages. |
| [Clean text](Processing/clean_text.py) | The cleaner normalises whitespace, joins wrapped lines and repairs ligatures. It saves separate copies in [Data/processed/cleaned/](Data/processed/cleaned/). |
| [Verify cleaning](Processing/validate_cleaning.py) | Check page order and review any unexpected word changes against the extracted text. |

## Build passages from PDF layout

This workflow starts from [raw PDFs](Data/raw/pdf/) and uses page geometry to reconstruct the text. The cleaned JSON from the previous section is used for the fixed-size comparison below.

```bash
python Processing/inspect_structure.py
python Processing/extract_layout.py
python Processing/build_hierarchy.py
python Processing/reading_order.py
python Processing/paragraphs.py
python Processing/chunking.py
```

| Stage | How it works | Output |
| --- | --- | --- |
| [Inspect structure](Processing/inspect_structure.py) and [extract layout](Processing/extract_layout.py) | Inspect PDF bookmarks and fonts, then label lines using typography and coordinates. | [Layout JSON](Data/processed/layout/) |
| [Build hierarchy](Processing/build_hierarchy.py) | Read the visual contents page, carry section names forward and check running headers. | [Pages with section paths](Data/processed/hierarchy/) |
| [Determine reading order](Processing/reading_order.py) | Detect columns, join wrapped headings and separate page numbers, running headers and image credits from the narrative. | [Ordered JSON and text previews](Data/processed/reading_order/) |
| [Group paragraphs](Processing/paragraphs.py) | Join wrapped lines, retain list items and check that the source line indices stay in order. | [1,701 text blocks](Data/processed/paragraphs/) |
| [Create chunks](Processing/chunking.py) | Pack blocks within each page, splitting long paragraphs as needed. Each passage retains its page, title and section path. | [380 paragraph-based chunks](Data/processed/chunks/) |

The layout rules assume a cover on page 1 and a table of contents on page 2. These six pages are excluded from embedding. The script detected columns on 41 of the remaining 162 pages. When adding a new document, check the [reading-order previews](Data/processed/reading_order/) against the PDF, especially on multi-column pages.

| Press kit | PDF pages | Pages embedded | Chunks |
| --- | ---: | ---: | ---: |
| [Perseverance landing](Data/raw/pdf/45585_mars_2020_landing_press_kit.pdf) | 72 | 70 | [158](Data/processed/chunks/45585_mars_2020_landing_press_kit.json) |
| [Ingenuity landing](Data/raw/pdf/45586_ingenuity_landing_press_kit.pdf) | 33 | 31 | [71](Data/processed/chunks/45586_ingenuity_landing_press_kit.json) |
| [Perseverance launch](Data/raw/pdf/mars_2020_launch_press_kit.pdf) | 63 | 61 | [151](Data/processed/chunks/mars_2020_launch_press_kit.json) |

### Compare with fixed-size chunks

Both methods use the `sentence-transformers/all-MiniLM-L6-v2` tokenizer with a 200-token target and zero overlap. For a baseline, run [tokenisation.py](Processing/tokenisation.py) and [fixed_chunking.py](Processing/fixed_chunking.py) on the [cleaned pages](Data/processed/cleaned/).

```bash
python Processing/tokenisation.py
python Processing/fixed_chunking.py
```

The [374 baseline chunks](Data/processed/chunks/fixed_200/) include character offsets into the cleaned pages. The embedding script reads only JSON files directly under `Data/processed/chunks/`. Keep the two sets separate because the same chunk ID can refer to different passages across strategies.

## Generate text embeddings

[generate_embeddings.py](Embeddings/generate_embeddings.py) encodes passage text with `BAAI/bge-large-en-v1.5`. It checks for empty text, duplicate IDs and passages that exceed the BGE token budget. It selects Apple MPS, CUDA or CPU in that order. The first run downloads the model unless it is already cached.

Switch back to the [Python 3.12 search environment](#1-set-up-the-search-environment) after producing new paragraph chunks.

macOS or Linux:

```bash
source .venv312/bin/activate
python Embeddings/generate_embeddings.py
```

Windows PowerShell:

```powershell
.\.venv312\Scripts\Activate.ps1
python Embeddings/generate_embeddings.py
```

The script replaces three files in [Data/processed/embeddings/](Data/processed/embeddings/). Keep them together when rebuilding or copying the dataset.

| File | Contents |
| --- | --- |
| [embeddings.npy](Data/processed/embeddings/embeddings.npy) | 380 normalised vectors, each with 1,024 float32 values |
| [chunks.json](Data/processed/embeddings/chunks.json) | Passage text, source metadata and BGE token counts in vector row order |
| [embedding_config.json](Data/processed/embeddings/embedding_config.json) | Model, sequence limit, batch size, device and run totals, including 54,140 content tokens |

### Refresh the Qdrant collection

After regenerating the embeddings, close any running search prompt. NumPy reads the new files on startup. For Qdrant, run `python VectorDB/create_vector_db.py` again before restarting search.

The builder derives a stable UUID from each chunk ID. Running it twice on the same data updates matching points without duplicating them. Each point contains the vector, passage text, source metadata and embedding model name.

If you removed documents or changed chunk IDs, the builder can leave old points behind. It checks the final count and reports a mismatch if extra points remain. To rebuild from scratch, close the database, move `Data/qdrant/` to a backup location and run the builder again.

## Trace a vector to its source

Row `i` in the NumPy array corresponds to record `i` in the metadata. Run this example in Python from the repository root with NumPy installed to find a passage about Curiosity’s robotic arm in the Perseverance Rover section on [page 29 of the landing press kit](Data/raw/pdf/45585_mars_2020_landing_press_kit.pdf#page=29).

```python
import json
from pathlib import Path
import numpy as np

folder = Path("Data/processed/embeddings")
vectors = np.load(folder / "embeddings.npy")
chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
assert len(chunks) == len(vectors)

target = "45585_mars_2020_landing_press_kit_p29_c2"
i = next(i for i, chunk in enumerate(chunks) if chunk["chunk_id"] == target)
chunk = chunks[i]
print(chunk["document_name"], chunk["page_number"], " → ".join(chunk["section_path"]))
print(vectors[i].shape, chunk["text"][:120])
```

## Data notes

- **Images:** Four images have a shorter side below the validator's 224-pixel threshold. They remain in the dataset.
- **Weather:** Curiosity uses `--` for unavailable readings. Wind speed, wind direction and absolute humidity are missing throughout this snapshot. Keep these readings as missing values.
- **Exoplanets:** Use `pl_name` to identify planets in this snapshot. The [report](Data/validation_report.json) flags 367 repeated `objectid` values, four publication dates with month `00` and three mass comparisons worth reviewing.

## Refresh the raw data

Activate the processing environment from [Rebuild the pipeline](#rebuild-the-pipeline). Run individual scripts from [Ingestion/](Ingestion/) only when you want to refresh a collection. For example, `python Ingestion/download_mars_weather.py` replaces the InSight CSV and raw JSON using NASA's `DEMO_KEY`. Place additional PDFs directly in [Data/raw/pdf/](Data/raw/pdf/).

On case-sensitive filesystems, the image, exoplanet and planetary downloaders write to `data/raw/` while the checked-in files live under `Data/raw/`. Check the destination before rebuilding to avoid mixing snapshots.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python cannot import `sentence_transformers` | Activate `.venv312` for search and embedding generation. Use `.venv` for PDF processing. |
| Search stays on CPU on a CUDA machine | The NumPy search supports CUDA when available to PyTorch. The Qdrant script currently selects MPS or CPU for query encoding. |
| Python cannot import `qdrant_client` | In `.venv312`, run `python -m pip install qdrant-client==1.21.0`. |
| Qdrant reports `Collection does not exist.` | Run the [database builder](VectorDB/create_vector_db.py) before starting Qdrant search. |
| The Qdrant storage folder is locked | Close any other process using the same local database before starting the builder or search. |
| The model cannot load offline | Run once with internet access so the model can be cached. The saved passage vectors alone cannot encode a new question. |
| Search reports a count mismatch or expects normalised embeddings | Restore all three [embedding files](Data/processed/embeddings/) from the same run or regenerate them together. Matching counts alone cannot detect shuffled metadata. |
| A new PDF is missing from results | Confirm it has a corresponding [chunk file](Data/processed/chunks/), regenerate embeddings and [refresh Qdrant](#refresh-the-qdrant-collection) if you use it. Restart the search prompt. |
| A new PDF fails hierarchy extraction | Check its second page and heading styles. The [hierarchy rules](Processing/build_hierarchy.py) assume the format of these three press kits. |
