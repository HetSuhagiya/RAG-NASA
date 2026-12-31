# RAG-NASA

RAG-NASA prepares NASA mission documents, Mars images and scientific tables for multimodal retrieval-augmented generation (RAG). The PDF pipeline reconstructs reading order, groups lines into paragraphs and embeds passages with their source page and section recorded alongside each vector.

**3 press kits · 168 PDF pages · 162 content pages · 380 text embeddings**

The [embedding files](Data/processed/embeddings/) cover PDF text only. Images and tables have been validated. The project does not yet include a search index, query interface or answer generation.

## Explore the data

| Collection | Included in this snapshot | Source or download script |
| --- | --- | --- |
| [Mars images](Data/raw/images/) | 100 JPEGs with NASA IDs, descriptions and source URLs in [image_metadata.csv](Data/raw/images/image_metadata.csv) | [NASA Image and Video Library](Ingestion/download_images.py) |
| [Exoplanets](Data/raw/csv/exoplanet_composite.csv) | 6,488 planets from the `pscomppars` table | [NASA Exoplanet Archive](Ingestion/download_csv.py) |
| [Planetary facts](Data/raw/csv/planetary_table_1.csv) | Measurements for 10 solar system bodies | [NASA Planetary Fact Sheet](Ingestion/download_planetary_data.py) |
| [Curiosity weather](Data/raw/csv/curiosity_weather.csv) | 4,745 observations with [field descriptions](Data/raw/csv/curiosity_weather_metadata.json) | [Curiosity weather feed](Ingestion/download_curosity_weather.py) |
| [InSight weather](Data/raw/csv/mars_weather.csv) | 7 Martian days of temperature, pressure and wind data | [InSight Weather API](Ingestion/download_mars_weather.py) |
| [Mission press kits](Data/raw/pdf/) | 3 PDFs covering Perseverance and Ingenuity, 168 pages total | [PDF extraction script](Processing/extract_pdf.py) |

## Quick start

The raw data and cleaned pages are included. These commands use a macOS or Linux shell and Python 3.9.6 for data processing. Embedding generation uses a separate Python 3.12 environment. Run the scripts from the project root.

> The repository includes the processed passages and embeddings. To inspect them without downloading the model, go directly to [Trace a vector to its source](#trace-a-vector-to-its-source).

```bash
git clone https://github.com/HetSuhagiya/RAG-NASA.git
cd RAG-NASA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas==2.3.3 numpy==2.0.2 Pillow==11.3.0 PyMuPDF==1.26.5
```

To check the existing outputs without rewriting any files, run the cleaning comparison first.

```bash
python Processing/validate_cleaning.py
```

For the included snapshot, expect **0 unexpected changes** across all three documents. The comparison allows for intentional edits such as removing standalone page numbers and expanding ligatures.

## Validate the data and clean PDF text

Validation replaces the report, and extraction and cleaning replace their respective JSON files. The raw inputs stay unchanged.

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

This workflow starts from [raw PDFs](Data/raw/pdf/) and uses page geometry to reconstruct the text. The cleaned JSON from the previous section is used for the fixed-size comparison below. The first tokenizer run needs internet access unless the model files are cached.

```bash
python -m pip install transformers==4.57.6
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

Run from the project root using Python 3.12. The virtual environment below lives outside the repository.

```bash
python3.12 -m venv ~/.venvs/rag-nasa-embeddings
source ~/.venvs/rag-nasa-embeddings/bin/activate
python -m pip install sentence-transformers==6.3.0 torch==2.16.0 transformers==5.27.1 numpy==2.6.0
python Embeddings/generate_embeddings.py
```

The script replaces three files in [Data/processed/embeddings/](Data/processed/embeddings/). Keep them together when rebuilding or copying the dataset.

| File | Contents |
| --- | --- |
| [embeddings.npy](Data/processed/embeddings/embeddings.npy) | 380 normalised vectors, each with 1,024 float32 values |
| [chunks.json](Data/processed/embeddings/chunks.json) | Passage text, source metadata and BGE token counts in vector row order |
| [embedding_config.json](Data/processed/embeddings/embedding_config.json) | Model, sequence limit, batch size, device and run totals, including 54,140 content tokens |

### Trace a vector to its source

Row `i` in the NumPy array corresponds to record `i` in the metadata. Run this example from the repository root to find a passage about Curiosity’s robotic arm in the Perseverance Rover section on [page 29 of the landing press kit](Data/raw/pdf/45585_mars_2020_landing_press_kit.pdf#page=29).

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

Install the optional download dependencies with `python -m pip install requests lxml`. Run individual scripts from [Ingestion/](Ingestion/) only when you want to refresh a collection. For example, `python Ingestion/download_mars_weather.py` replaces the InSight CSV and raw JSON using NASA's `DEMO_KEY`. Place additional PDFs directly in [Data/raw/pdf/](Data/raw/pdf/).

On case-sensitive filesystems, the image, exoplanet and planetary downloaders write to `data/raw/` while the checked-in files live under `Data/raw/`. Check the destination before rebuilding to avoid mixing snapshots.
