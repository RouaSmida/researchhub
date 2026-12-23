# External venue rankings

Used by `pipeline/build_venue_ranks.py` (matching rules: `engine/venues.py`). Both are external
signals about the **venue**, not judgements of a paper.

| File | Source | Content |
|---|---|---|
| `core_ICORE2026.csv` | CORE Conference Portal, ICORE2026 edition: <https://portal.core.edu.au/conf-ranks/> (export of all venues, downloaded 23 December 2026) | 987 conferences, 800 ranked A*, A, B or C |
| `scimagojr_2025.csv` | SCImago Journal & Country Rank, 2025 journal ranking: <https://www.scimagojr.com/journalrank.php> (CSV download, saved 23 December 2026) | 31,087 sources with a best quartile Q1 to Q4 |

## Not in git: how to get the files

Neither site states that its data may be redistributed (both refuse automated access, so the terms could not
be checked from a script), and the SJR file is 11 MB. The two CSVs are therefore git-ignored and travel in the
Drive data zip (`scripts/package_submission.sh` adds `data/external/`). To download them yourself:

1. **CORE**: open <https://portal.core.edu.au/conf-ranks/>, choose source **ICORE2026**, search with an empty
   query (all venues), click **Export** and save the CSV as `data/external/core_ICORE2026.csv`.
2. **SCImago**: open <https://www.scimagojr.com/journalrank.php>, keep all subject areas and year **2025**, click
   **Download data** and save the file as `data/external/scimagojr_2025.csv` (semicolon-separated, UTF-8 with BOM).
   The site blocks scripted downloads; use a browser.

Then run `python -m pipeline.build_venue_ranks` and `python -m pipeline.seed_db`.

## What else the Drive zip leaves out

To keep the archive small (149 MB), the zip leaves out files that a documented command re-downloads or rebuilds:

| Left out | Size | Get it back with |
| --- | --- | --- |
| `artifacts/hf/` (SPECTER2 base weights, proximity and adhoc_query adapters, from Hugging Face) | about 430 MB | `python -m pipeline.fetch_assistant_models` (needed by the Assistant's dense retrieval and the word attribution) |
| `artifacts/attribution_cache.jsonl` (cache of the attribution evaluation) | 2 MB | `python -m pipeline.eval_attribution` (results already in `reports/token_attribution_eval.json`) |
| `data/enriched/openalex_raw.jsonl` (raw OpenAlex responses) | 144 MB | `python pipeline/enrich_openalex.py` (nothing downstream reads it) |
| `data/raw/` (CiteULike-a) | | `git clone https://github.com/js05212/citeulike-a data/raw/citeulike-a` |

## How to cite

- CORE: Computing Research and Education Association of Australasia (CORE). *ICORE2026 Conference Rankings*. CORE Conference Portal, <https://portal.core.edu.au/conf-ranks/>, accessed 23 December 2026.
- SCImago: SCImago (2026). *SJR — SCImago Journal & Country Rank* [Portal], 2025 data. Retrieved 23 December 2026 from <https://www.scimagojr.com>.

## Caveats

- The rankings rate venues **today** (2026 editions); most CiteULike-a papers were published in 2000-2010.
- SJR quartiles are per subject category; the file's "SJR Best Quartile" (the best one) is used.
- CORE covers computing venues only; papers in other conferences have no rank and show nothing.
