"""Match the OpenAlex venues of the papers to CORE (conferences) and SCImago (journals).

Inputs
    data/enriched/openalex_raw.jsonl     the OpenAlex work of each matched paper (primary_location.source:
                                         display_name, type, issn)
    data/external/core_ICORE2026.csv     CORE export, no header: id, title, acronym, edition, rank, ...
    data/external/scimagojr_<year>.csv   SCImago export (";"-separated), the latest year present;
                                         optional: without it only conferences are ranked

Outputs
    data/processed/venue_ranks.parquet   one row per ranked paper (pipeline/seed_db.py copies it to papers)
    reports/venue_ranks.json             coverage, rank counts, 10 sample matches and the closest
                                         rejected candidates, for checking the matcher by hand

Matching rules and the tier scale: engine/venues.py.

Run: PYTHONPATH=. .venv/bin/python -m pipeline.build_venue_ranks
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from engine.data import REPO_ROOT, REPORTS_DIR, load_papers
from engine.venues import (
    ACRONYM_NAME_MIN, CONFERENCE_RANKS, JOURNAL_RANKS, NAME_MIN, VENUE_RANKS_PATH, match_conference, name_key,
    normalise_issn, normalise_title,
)

EXTERNAL_DIR = REPO_ROOT / "data" / "external"
RAW_PATH = REPO_ROOT / "data" / "enriched" / "openalex_raw.jsonl"
OPENALEX_PATH = REPO_ROOT / "data" / "enriched" / "openalex.parquet"
CORE_PATH = EXTERNAL_DIR / "core_ICORE2026.csv"
CORE_EDITION = "CORE ICORE2026"
REPORT_PATH = REPORTS_DIR / "venue_ranks.json"
JOURNAL_TYPES = {"journal", "book series"}
SEED = 2027


# --------------------------------------------------------------------------- inputs
def paper_sources() -> pd.DataFrame:
    """paper_id, source_id, name, type, issns: the primary-location source of every matched paper."""
    matched = pd.read_parquet(OPENALEX_PATH, columns=["paper_id", "match_status"])
    matched_ids = set(matched.loc[matched["match_status"] == "matched", "paper_id"])
    latest: dict[int, dict] = {}
    with RAW_PATH.open() as raw:
        for line in raw:
            record = json.loads(line)
            latest[record["paper_id"]] = record        # later fetches replace earlier ones
    rows = []
    for paper_id, record in latest.items():
        if paper_id not in matched_ids:
            continue
        source = ((record.get("work") or {}).get("primary_location") or {}).get("source") or {}
        if source.get("display_name"):
            rows.append({"paper_id": int(paper_id), "source_id": source.get("id"), "name": source["display_name"],
                         "type": source.get("type"), "issns": [normalise_issn(i) for i in source.get("issn") or []]})
    return pd.DataFrame(rows)


def load_core() -> pd.DataFrame:
    core = pd.read_csv(CORE_PATH, header=None, usecols=[0, 1, 2, 3, 4],
                       names=["core_id", "title", "acronym", "edition", "rank"])
    core["title"] = core["title"].str.strip()
    core["acronym"] = core["acronym"].fillna("").str.strip().str.upper()
    core["key"] = core["title"].map(name_key)
    return core          # every row: an unranked CORE venue must win over a wrong ranked neighbour


def latest_sjr() -> tuple[pd.DataFrame | None, str | None]:
    files = sorted(EXTERNAL_DIR.glob("scimagojr_*.csv"))
    if not files:
        return None, None
    path = files[-1]
    year = re.search(r"(\d{4})", path.stem).group(1)
    sjr = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig")
    sjr = sjr.rename(columns={"SJR Best Quartile": "quartile"})
    sjr = sjr[sjr["quartile"].isin(JOURNAL_RANKS)].reset_index(drop=True)
    sjr["issn_list"] = sjr["Issn"].fillna("").map(lambda value: [normalise_issn(i) for i in value.split(",") if i.strip()])
    sjr["norm_title"] = sjr["Title"].map(normalise_title)
    return sjr, f"SJR {year}"


# --------------------------------------------------------------------------- matching
def closest_conference(name: str, core: pd.DataFrame) -> dict:
    """The best name candidate even below the threshold (for the rejected-candidates list)."""
    best = process.extractOne(name_key(name), core["key"].tolist(), scorer=fuzz.token_sort_ratio)
    row = core.iloc[best[2]]
    return {"openalex_name": name, "closest_core": row["title"], "acronym": row["acronym"], "score": round(best[1], 1)}


def match_journal(name: str, issns: list[str], sjr: pd.DataFrame, by_issn: dict[str, int],
                  by_title: dict[str, int]) -> dict | None:
    for issn in issns:
        if issn in by_issn:
            row = sjr.iloc[by_issn[issn]]
            return {"rank": row["quartile"], "matched_title": row["Title"], "acronym": "", "method": "issn", "score": 100.0}
    index = by_title.get(normalise_title(name))
    if index is not None:
        row = sjr.iloc[index]
        return {"rank": row["quartile"], "matched_title": row["Title"], "acronym": "", "method": "title", "score": 100.0}
    return None


# --------------------------------------------------------------------------- main
def main() -> None:
    n_papers = len(load_papers())
    sources = paper_sources()
    core = load_core()
    sjr, sjr_edition = latest_sjr()
    by_issn: dict[str, int] = {}
    by_title: dict[str, int] = {}
    if sjr is not None:
        for index, row in sjr.iterrows():
            for issn in row["issn_list"]:
                by_issn.setdefault(issn, index)
            by_title.setdefault(row["norm_title"], index)

    venues = sources.drop_duplicates("name")[["name", "type", "issns"]]
    matches: dict[str, dict] = {}
    rejected, matched_unranked = [], []
    for venue in venues.itertuples():
        if venue.type == "conference":
            match = match_conference(venue.name, core)
            if match and match["rank"] in CONFERENCE_RANKS:
                matches[venue.name] = {**match, "source": CORE_EDITION}
            elif match:
                matched_unranked.append({"openalex_name": venue.name, "core": match["matched_title"],
                                         "core_rank": match["rank"]})
            elif name_key(venue.name):
                rejected.append(closest_conference(venue.name, core))
        elif venue.type in JOURNAL_TYPES and sjr is not None:
            match = match_journal(venue.name, venue.issns, sjr, by_issn, by_title)
            if match:
                matches[venue.name] = {**match, "source": sjr_edition}

    rows = []
    for paper in sources.itertuples():
        match = matches.get(paper.name)
        if match:
            rows.append({"paper_id": paper.paper_id, "venue_name": paper.name, "venue_type": paper.type,
                         "venue_rank": match["rank"], "venue_rank_source": match["source"],
                         "matched_title": match["matched_title"], "match_method": match["method"],
                         "match_score": match["score"]})
    ranked = pd.DataFrame(rows, columns=["paper_id", "venue_name", "venue_type", "venue_rank", "venue_rank_source",
                                         "matched_title", "match_method", "match_score"])
    VENUE_RANKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_parquet(VENUE_RANKS_PATH, index=False)

    status = pd.read_parquet(OPENALEX_PATH, columns=["is_retracted"])["is_retracted"]
    retracted, known_status = int(status.fillna(False).astype(bool).sum()), int(status.notna().sum())
    conference_papers = int((sources["type"] == "conference").sum())
    journal_papers = int(sources["type"].isin(JOURNAL_TYPES).sum())
    rng = np.random.default_rng(SEED)
    matched_venues = pd.DataFrame([{"openalex_name": name, **match} for name, match in matches.items()])
    samples = []
    for source in sorted(matched_venues["source"].unique()) if len(matched_venues) else []:
        subset = matched_venues[matched_venues["source"] == source]
        n = 10 if sjr is None else 5
        samples += subset.iloc[rng.permutation(len(subset))[:n]].to_dict("records")
    rejected = sorted(rejected, key=lambda row: -row["score"])[:10]
    report = {
        "sources": {"conferences": f"{CORE_EDITION} (portal.core.edu.au/conf-ranks), {len(core)} venues, "
                                   f"{int(core['rank'].isin(CONFERENCE_RANKS).sum())} ranked A*-C",
                    "journals": (f"{sjr_edition} (scimagojr.com), {len(sjr)} with a quartile" if sjr is not None
                                 else "SCImago file not present: journals not ranked yet")},
        "rules": {"conference_name_min": NAME_MIN, "acronym_name_min": ACRONYM_NAME_MIN,
                  "conference_subset": "all >= 3 distinctive words of the OpenAlex name in the CORE name, >= 60% of it",
                  "excluded": "workshops, companions, extended abstracts, posters, demos",
                  "journals": "ISSN, else exact normalised title"},
        "papers": n_papers,
        "papers_with_openalex_venue": len(sources),
        "coverage": {
            "all_papers": round(len(ranked) / n_papers, 3),
            "papers_with_a_venue": round(len(ranked) / max(len(sources), 1), 3),
            "conference_papers": round(int((ranked["venue_type"] == "conference").sum()) / max(conference_papers, 1), 3),
            "journal_papers": (round(int(ranked["venue_type"].isin(JOURNAL_TYPES).sum()) / max(journal_papers, 1), 3)
                               if sjr is not None else None),
            "ranked_papers": len(ranked), "conference_papers_total": conference_papers,
            "journal_papers_total": journal_papers,
            "conference_venues_matched": int((matched_venues["source"] == CORE_EDITION).sum()) if len(matched_venues) else 0,
            "conference_venues_total": int((venues["type"] == "conference").sum()),
            "conference_venues_in_core_but_unranked": len(matched_unranked),
        },
        "rank_counts": ranked["venue_rank"].value_counts().to_dict(),
        "match_methods": ranked.drop_duplicates("venue_name")["match_method"].value_counts().to_dict(),
        "sample_matches": samples,
        "closest_rejected_conferences": rejected,
        "matched_to_unranked_core_venues": matched_unranked,
        "retraction": {"flag": "papers.is_retracted from OpenAlex (badge and 'exclude retracted' filter kept)",
                       "retracted_papers": retracted, "papers_with_known_status": known_status},
    }
    REPORT_PATH.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({key: value for key, value in report.items() if key not in ("sample_matches", "closest_rejected_conferences")}, indent=1))
    print("\nsample matches:")
    for sample in samples:
        print(f"  {sample['openalex_name']!r} -> {sample['matched_title']!r} [{sample['acronym']}] "
              f"{sample['rank']} ({sample['method']}, {sample['score']})")
    print(f"\nmatched to CORE venues without an A*-C rank: {len(matched_unranked)}, e.g.")
    for row in matched_unranked[:5]:
        print(f"  {row['openalex_name']!r} -> {row['core']!r} ({row['core_rank']})")
    print("\nclosest rejected conference names:")
    for row in rejected:
        print(f"  {row['openalex_name']!r} ~ {row['closest_core']!r} [{row['acronym']}] {row['score']}")


if __name__ == "__main__":
    main()
