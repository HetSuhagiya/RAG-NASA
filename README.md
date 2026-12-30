# RAG-NASA

RAG-NASA prepares NASA mission documents, Mars images and scientific tables for multimodal retrieval-augmented generation (RAG). The repository includes the raw data, validation results and cleaned PDF text. Each page retains its source filename and page number so future answers can cite the original document.

**Current scope:** Data collection, validation, PDF extraction and text cleaning. Chunking, embeddings, search and answer generation are still to come.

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

The data is included in the repository. You can run the pipeline offline after installing dependencies. These commands use a macOS or Linux shell and the package versions tested with Python 3.9.6.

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

## Rebuild the outputs

Run these commands from the repository root. Validation replaces the report, and extraction and cleaning replace their respective JSON files. The raw inputs stay unchanged.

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

## Trace a page back to its source

For example, compare the [Perseverance launch press kit](Data/raw/pdf/mars_2020_launch_press_kit.pdf) with its [extracted pages](Data/processed/pdf/mars_2020_launch_press_kit.json) and [cleaned pages](Data/processed/cleaned/mars_2020_launch_press_kit.json). Each JSON file contains an ordered list of page records. The first cleaned record is shown below.

```json
{
  "document_name": "mars_2020_launch_press_kit.pdf",
  "page_number": 1,
  "text": "Mars 2020 Perseverance\nLaunch Press Kit\nJUNE 2020\nwww.nasa.gov\nNational Aeronautics and Space Administration",
  "word_count": 14,
  "character_count": 108
}
```

Use `document_name` and `page_number` together for citations. Page numbers start at 1 and follow the PDF's page order.

## Data notes

- **Images:** Four images have a shorter side below the validator's 224-pixel threshold. They remain in the dataset.
- **Weather:** Curiosity uses `--` for unavailable readings. Wind speed, wind direction and absolute humidity are missing throughout this snapshot. Keep these readings as missing values.
- **Exoplanets:** Use `pl_name` to identify planets in this snapshot. The [report](Data/validation_report.json) flags 367 repeated `objectid` values, four publication dates with month `00` and three mass comparisons worth reviewing.

## Refresh the raw data

Install the optional download dependencies with `python -m pip install requests lxml`. Run individual scripts from [Ingestion/](Ingestion/) only when you want to refresh a collection. For example, `python Ingestion/download_mars_weather.py` replaces the InSight CSV and raw JSON using NASA's `DEMO_KEY`. Place additional PDFs directly in [Data/raw/pdf/](Data/raw/pdf/).

On case-sensitive filesystems, the image, exoplanet and planetary downloaders write to `data/raw/` while the checked-in files live under `Data/raw/`. Check the destination before rebuilding to avoid mixing snapshots.
