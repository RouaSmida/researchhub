# External venue rankings

Used by `pipeline/build_venue_ranks.py` (matching rules: `engine/venues.py`). Both are external
signals about the **venue**, not judgements of a paper.

| File | Source | Content |
|---|---|---|
| `core_ICORE2026.csv` | CORE Conference Portal, ICORE2026 edition: <https://portal.core.edu.au/conf-ranks/> (export of all venues, downloaded 23 December 2026) | 987 conferences, 800 ranked A*, A, B or C |
| `scimagojr_2025.csv` | SCImago Journal & Country Rank, 2025 journal ranking: <https://www.scimagojr.com/journalrank.php> (CSV download, saved 23 December 2026) | 31,087 sources with a best quartile Q1 to Q4 |

## How to cite

- CORE: Computing Research and Education Association of Australasia (CORE). *ICORE2026 Conference Rankings*. CORE Conference Portal, <https://portal.core.edu.au/conf-ranks/>, accessed 23 December 2026.
- SCImago: SCImago (2026). *SJR — SCImago Journal & Country Rank* [Portal], 2025 data. Retrieved 23 December 2026 from <https://www.scimagojr.com>.

## Caveats

- The rankings rate venues **today** (2026 editions); most CiteULike-a papers were published in 2000-2010.
- SJR quartiles are per subject category; the file's "SJR Best Quartile" (the best one) is used.
- CORE covers computing venues only; papers in other conferences have no rank and show nothing.
