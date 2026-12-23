"""OpenAlex metadata as the engine uses it: one row per paper_id, and directed citations.

Source: data/enriched/openalex.parquet (pipeline/enrich_openalex.py --finalize). Every column is
nullable: a paper OpenAlex did not match keeps nulls, and every consumer treats null as "unknown"
(filters keep it, rules stay silent), never as a value.

- load_metadata()            : publication_year, doc_type, is_retracted, venue, venue_type,
                               cited_by_count, author_ids / author_names (in author order), doi, and
                               venue_rank / venue_rank_source (engine/venues.py; null = no rank).
                               Used by the re-ranker filters, the same_author and venue rules and trends.
- directed_citations(table)  : (citing_id, cited_id) for every OpenAlex referenced_works link
                               between two dataset papers. CiteULike-a's citations.dat only says
                               that two papers are linked; this gives the direction where known.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engine.data import ARTIFACTS_DIR, N_PAPERS
from engine.topics import OPENALEX_PATH
from engine.venues import load_venue_ranks

DIRECTED_CITATIONS_PATH = ARTIFACTS_DIR / "citations_directed.parquet"
METADATA_COLUMNS = ["publication_year", "doc_type", "is_retracted", "venue", "venue_type", "cited_by_count",
                    "author_ids", "author_names", "doi", "openalex_id"]


def load_metadata(path: Path = OPENALEX_PATH) -> pd.DataFrame | None:
    """Metadata indexed by paper_id (all N_PAPERS rows), or None before the enrichment exists."""
    if not path.exists():
        return None
    table = pd.read_parquet(path, columns=["paper_id", *METADATA_COLUMNS]).set_index("paper_id")
    table = table.reindex(np.arange(N_PAPERS))
    table.index.name = "paper_id"
    ranks = load_venue_ranks()
    table["venue_rank"] = ranks["venue_rank"].reindex(table.index) if ranks is not None else None
    table["venue_rank_source"] = ranks["venue_rank_source"].reindex(table.index) if ranks is not None else None
    return table


def directed_citations(table: pd.DataFrame) -> pd.DataFrame:
    """(citing_id, cited_id) pairs between dataset papers, from OpenAlex referenced_works.

    table: the enrichment parquet (paper_id, openalex_id, referenced_works). Two dataset papers
    matched to the same OpenAlex work (duplicates) both receive its links; self-links are dropped.
    """
    by_work: dict[str, list[int]] = {}
    for paper_id, work_id in zip(table["paper_id"], table["openalex_id"]):
        if isinstance(work_id, str):
            by_work.setdefault(work_id, []).append(int(paper_id))
    pairs = set()
    for paper_id, references in zip(table["paper_id"], table["referenced_works"]):
        if references is None:
            continue
        for work_id in references:
            for cited in by_work.get(work_id, ()):
                if cited != paper_id:
                    pairs.add((int(paper_id), cited))
    rows = sorted(pairs)
    return pd.DataFrame(rows, columns=["citing_id", "cited_id"]).astype("int32")


def load_directed_citations(path: Path = DIRECTED_CITATIONS_PATH) -> pd.DataFrame:
    """The saved directed pairs (pipeline/build_openalex.py); empty before they exist."""
    if not path.exists():
        return pd.DataFrame({"citing_id": pd.Series(dtype="int32"), "cited_id": pd.Series(dtype="int32")})
    return pd.read_parquet(path)
