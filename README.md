# RAG-NASA

Search NASA press kits about the Perseverance rover and Ingenuity helicopter by asking a question in plain English. The [command-line search](Retrieval/semantic_search.py) returns five passages with their PDF filename, page number and section. You can read the evidence in context before citing it.

**3 press kits · 168 PDF pages · 162 searchable pages · 380 passages**

This project implements retrieval for a retrieval-augmented generation (RAG) system. It returns the original passages without generating an answer. The [Mars images and scientific tables](#explore-the-data) have been collected and validated separately. Search currently covers PDF text only.

[Run a search](#run-a-search) · [Understand the results](#understand-the-results) · [Explore the data](#explore-the-data) · [Rebuild the pipeline](#rebuild-the-pipeline) · [Troubleshooting](#troubleshooting)

## Run a search

The [saved embeddings](Data/processed/embeddings/) are included, so you can search without reprocessing the PDFs. You need Python 3.12 and the [search script](Retrieval/semantic_search.py). Run the commands from the project root.

> You can [inspect the saved vectors](#trace-a-vector-to-its-source) using NumPy alone, without downloading the search model.

If you need a copy of the repository, start here. Skip this step if you already have the project open.

```bash
git clone https://github.com/HetSuhagiya/RAG-NASA.git
cd RAG-NASA
```

### 1. Set up the search environment

For a new environment, run these commands once. The versions match the local Python 3.12 environment used to test search.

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

### 2. Start the interactive prompt

macOS or Linux:

```bash
source .venv312/bin/activate
python Retrieval/semantic_search.py
```

Windows PowerShell:

```powershell
.\.venv312\Scripts\Activate.ps1
python Retrieval/semantic_search.py
```

The first run downloads `BAAI/bge-large-en-v1.5` unless it is already cached. Search uses Apple MPS when available, then CUDA, then CPU. Once you see `Enter your question:`, type a question and press Enter. You can ask more questions without reloading the model. Type `exit` to quit.

## Understand the results

These two questions were tested against the included passages. Each link opens the source PDF. Use the listed page number if your viewer opens the cover.

| Question | Highest-ranked passage | What to look for |
| --- | --- | --- |
| How does Ingenuity fly in the thin Martian atmosphere? | [Ingenuity landing press kit, p. 4](Data/raw/pdf/45586_ingenuity_landing_press_kit.pdf#page=4) | The helicopter's low mass and large, fast-spinning rotor blades |
| Where did Perseverance land? | [Perseverance landing press kit, p. 63](Data/raw/pdf/45585_mars_2020_landing_press_kit.pdf#page=63) | Jezero Crater and its location within Isidis Planitia |

For the Ingenuity question, the first result began with this metadata.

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
- **Section and tokens** show where the passage belongs and its length under the chunking tokenizer. The passage text follows the metadata.

These press kits describe the missions at the time of publication. For example, the landing kit describes Jezero Crater as the planned landing site. Use the source wording when distinguishing plans from later outcomes.

### How ranking works

[semantic_search.py](Retrieval/semantic_search.py) loads the saved vectors, passage metadata and model configuration. It prefixes the question with the BGE retrieval instruction and encodes it with the same model used for the passages. Both query and passage vectors have unit length, so their dot product gives cosine similarity.

NumPy compares the query with all 380 rows and sorts the scores from highest to lowest. No vector database or separate indexing step is needed. Change `TOP_K` in the script to adjust the number of results. The terminal reports query encoding time separately from vector search time.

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

Use a separate environment for ingestion and PDF processing. These versions were tested with Python 3.9.6. Run the following from the repository root in a new shell. The first use of the MiniLM tokenizer requires internet access unless it is cached.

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

Activate the processing environment with `source .venv/bin/activate`. Install the optional download dependencies with `python -m pip install requests lxml`. Run individual scripts from [Ingestion/](Ingestion/) only when you want to refresh a collection. For example, `python Ingestion/download_mars_weather.py` replaces the InSight CSV and raw JSON using NASA's `DEMO_KEY`. Place additional PDFs directly in [Data/raw/pdf/](Data/raw/pdf/).

On case-sensitive filesystems, the image, exoplanet and planetary downloaders write to `data/raw/` while the checked-in files live under `Data/raw/`. Check the destination before rebuilding to avoid mixing snapshots.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python cannot import `sentence_transformers` | Activate `.venv312` for search and embedding generation. Use `.venv` for PDF processing. |
| Search stays on CPU on a Windows or Linux GPU machine | Confirm CUDA is available to PyTorch. Search selects MPS, then CUDA, then CPU. |
| The model cannot load offline | Run once with internet access so the model can be cached. The saved passage vectors alone cannot encode a new question. |
| Search reports a count mismatch or expects normalised embeddings | Restore all three [embedding files](Data/processed/embeddings/) from the same run or regenerate them together. Matching counts alone cannot detect shuffled metadata. |
| A new PDF is missing from results | Confirm it has a corresponding [chunk file](Data/processed/chunks/), regenerate embeddings and restart the search prompt. |
| A new PDF fails hierarchy extraction | Check its second page and heading styles. The [hierarchy rules](Processing/build_hierarchy.py) assume the format of these three press kits. |
