"""Enrich CiteULike-a papers with OpenAlex metadata (year, authors, venue, taxonomy, references).

Input : data/processed/papers.parquet (paper_id, title, ...), from pipeline/load_raw.py
        .env with OPENALEX_API_KEY (and OPENALEX_EMAIL, sent in the User-Agent)
Output: data/enriched/openalex_raw.jsonl  one JSON line per processed paper (checkpoint)
        data/enriched/openalex.parquet    flat table, one row per paper_id (with --finalize)

How matching works
1. Batch search: up to --batch-size titles are combined in ONE request,
   `search.title=(t1 words) OR (t2 words) OR ...`. Inside a group, adjacent words are AND-ed,
   so each group finds works whose title contains all the words of one of our titles.
   OpenAlex bills a search the same ($0.001) whatever the number of OR terms, so batching
   10 titles makes the matching ~10x cheaper than one request per paper.
2. For each title, every returned work is a candidate; the best one by rapidfuzz
   token_sort_ratio on normalised titles is accepted if its score is >= 90.
3. Fallback: titles that failed in the batch get one search of their own, with their words
   OR-ed (so a single differing word, a typo or a LaTeX remnant does not kill the match).
4. Still below 90 -> recorded as "unmatched" with the best candidate and its score.

Budget and politeness
- The key is sent in the Authorization header and never printed.
- Searches with more than 5 boolean operators are limited to 2 per second (free key), so all
  requests are spaced by MIN_SECONDS_BETWEEN_REQUESTS.
- 429 (per-second limit) and 5xx are retried with exponential backoff (honouring Retry-After).
- After each call, X-RateLimit-Remaining-USD is read; the run stops cleanly when less than
  5% of the daily budget is left, or on a 429 whose reason is "daily_budget".
- Every result is appended to the jsonl immediately; a rerun skips paper_ids already there.

Run from the repository root:
    python pipeline/enrich_openalex.py --limit 50      # test run on the next 50 papers
    python pipeline/enrich_openalex.py                 # process everything (resumes)
    python pipeline/enrich_openalex.py --finalize      # jsonl -> data/enriched/openalex.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from rapidfuzz import fuzz

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPERS_PATH = REPO_ROOT / "data" / "processed" / "papers.parquet"
ENRICHED_DIR = REPO_ROOT / "data" / "enriched"
RAW_JSONL = ENRICHED_DIR / "openalex_raw.jsonl"
FINAL_PARQUET = ENRICHED_DIR / "openalex.parquet"

API_URL = "https://api.openalex.org/works"
SELECT_FIELDS = [
    "id", "doi", "display_name", "publication_year", "type", "cited_by_count", "is_retracted",
    "authorships", "primary_location", "primary_topic", "referenced_works",
]
MATCH_THRESHOLD = 90
DEFAULT_BATCH_SIZE = 10
BATCH_PER_PAGE = 100         # max documented page size; cost does not depend on it
FALLBACK_PER_PAGE = 25
FALLBACK_MAX_WORDS = 25      # keeps the OR query well under the 1,500-character cap
MIN_SECONDS_BETWEEN_REQUESTS = 0.55  # boolean-heavy searches: 2 requests/second on a free key
MAX_RETRIES = 6
BUDGET_STOP_FRACTION = 0.05  # stop when less than 5% of the daily budget remains
REQUEST_TIMEOUT_SECONDS = 60

# Short words that carry no signal for the OR-ed fallback query.
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is", "it",
    "of", "on", "or", "not", "the", "to", "via", "with", "its", "their", "using", "based",
}


class BudgetExhausted(Exception):
    """Raised when the daily budget is (almost) spent: the run must stop cleanly."""


# --------------------------------------------------------------------------- #
# Title normalisation
# --------------------------------------------------------------------------- #
def normalize_title(title: str) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces: 'Café-Net: A, B' -> 'cafe net a b'."""
    decomposed = unicodedata.normalize("NFKD", title or "")
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    words = re.sub(r"[^0-9a-z]+", " ", ascii_only.lower()).split()
    return " ".join(words)


def batch_query(titles: list[str]) -> str:
    """'(words of t1) OR (words of t2) ...'. Lowercase words can never be read as AND/OR/NOT."""
    groups = [f"({normalize_title(title)})" for title in titles if normalize_title(title)]
    return " OR ".join(groups)


def fallback_query(title: str) -> str:
    """'word1 OR word2 OR ...' of the distinctive words: tolerant to one wrong or missing word."""
    words = [w for w in normalize_title(title).split() if w not in STOP_WORDS and len(w) > 1]
    unique_words = list(dict.fromkeys(words))[:FALLBACK_MAX_WORDS]
    return " OR ".join(unique_words)


def best_candidate(title: str, candidates: list[dict]) -> tuple[dict | None, float]:
    """Return the candidate whose title is closest to `title`, and its score (0-100).

    Ties (e.g. a preprint and the journal version with the same title) go to the work with
    more citations, which is usually the canonical version.
    """
    target = normalize_title(title)
    best, best_key = None, (-1.0, -1)
    for work in candidates:
        score = fuzz.token_sort_ratio(target, normalize_title(work.get("display_name") or ""))
        key = (score, work.get("cited_by_count") or 0)
        if key > best_key:
            best, best_key = work, key
    return best, max(best_key[0], 0.0)


# --------------------------------------------------------------------------- #
# HTTP client with rate limit, retries and budget tracking
# --------------------------------------------------------------------------- #
class OpenAlexClient:
    """Small wrapper around requests.Session for the /works search endpoint."""

    def __init__(self, api_key: str, email: str) -> None:
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.session.headers["User-Agent"] = f"researchhub-course-project (mailto:{email})"
        self.last_request_at = 0.0
        self.request_counts: Counter[str] = Counter()
        self.spent_usd = 0.0
        self.budget_limit_usd: float | None = None
        self.budget_remaining_usd: float | None = None

    def _wait_for_slot(self) -> None:
        """Global rate limit: never send two requests closer than MIN_SECONDS_BETWEEN_REQUESTS."""
        elapsed = time.monotonic() - self.last_request_at
        if elapsed < MIN_SECONDS_BETWEEN_REQUESTS:
            time.sleep(MIN_SECONDS_BETWEEN_REQUESTS - elapsed)
        self.last_request_at = time.monotonic()

    def _read_budget_headers(self, response: requests.Response) -> None:
        """Record this call's cost and the remaining daily budget from the X-RateLimit-* headers."""
        headers = response.headers
        if "X-RateLimit-Cost-USD" in headers:
            self.spent_usd += float(headers["X-RateLimit-Cost-USD"])
        if "X-RateLimit-Limit-USD" in headers:
            self.budget_limit_usd = float(headers["X-RateLimit-Limit-USD"])
        if "X-RateLimit-Remaining-USD" in headers:
            self.budget_remaining_usd = float(headers["X-RateLimit-Remaining-USD"])

    def budget_is_low(self) -> bool:
        if self.budget_limit_usd is None or self.budget_remaining_usd is None:
            return False
        return self.budget_remaining_usd < BUDGET_STOP_FRACTION * self.budget_limit_usd

    def search_titles(self, query: str, per_page: int, kind: str) -> list[dict]:
        """Run one `search.title` request and return its results, retrying transient errors."""
        params = {"search.title": query, "per_page": per_page, "select": ",".join(SELECT_FIELDS)}
        for attempt in range(MAX_RETRIES + 1):
            self._wait_for_slot()
            try:
                response = self.session.get(API_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
            except requests.RequestException as error:
                wait = min(2 ** attempt, 60)
                print(f"    network error ({type(error).__name__}), retry in {wait}s")
                time.sleep(wait)
                continue

            self._read_budget_headers(response)
            if response.status_code == 200:
                self.request_counts[kind] += 1
                return response.json()["results"]

            if response.status_code == 429 and "daily_budget" in response.text:
                raise BudgetExhausted("OpenAlex says the daily budget is used up")
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = float(response.headers.get("Retry-After", 0) or 0)
                wait = min(max(retry_after, 2 ** attempt), 60)
                print(f"    HTTP {response.status_code}, retry {attempt + 1}/{MAX_RETRIES} in {wait:.0f}s")
                time.sleep(wait)
                continue
            # 400/403 etc.: a bug or a bad key, retrying will not help.
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
        raise RuntimeError(f"giving up after {MAX_RETRIES} retries")


# --------------------------------------------------------------------------- #
# Matching and checkpointing
# --------------------------------------------------------------------------- #
def load_processed_ids(path: Path) -> set[int]:
    """paper_ids already in the checkpoint file (skipped on resume)."""
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as handle:
        return {json.loads(line)["paper_id"] for line in handle if line.strip()}


def make_record(paper_id: int, title: str, work: dict | None, score: float, stage: str) -> dict:
    """One checkpoint line: the decision, the score and the full OpenAlex work if matched."""
    matched = work is not None and score >= MATCH_THRESHOLD
    return {
        "paper_id": int(paper_id),
        "title": title,
        "status": "matched" if matched else "unmatched",
        "score": round(float(score), 1),
        "stage": stage,  # "batch" or "fallback": which query found the final candidate
        "best_candidate_title": work.get("display_name") if work else None,
        "work": work if matched else None,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def process_batch(client: OpenAlexClient, batch: pd.DataFrame) -> list[dict]:
    """Match one batch of papers: one OR-search, then a fallback search per failed title."""
    candidates = client.search_titles(batch_query(batch["title"].tolist()), BATCH_PER_PAGE, "batch")
    records = []
    for paper_id, title in zip(batch["paper_id"], batch["title"]):
        work, score = best_candidate(title, candidates)
        stage = "batch"
        if score < MATCH_THRESHOLD and fallback_query(title):
            fallback_results = client.search_titles(fallback_query(title), FALLBACK_PER_PAGE, "fallback")
            fallback_work, fallback_score = best_candidate(title, fallback_results)
            if fallback_score > score:
                work, score, stage = fallback_work, fallback_score, "fallback"
        records.append(make_record(paper_id, title, work, score, stage))
    return records


def run_enrichment(limit: int | None, batch_size: int) -> None:
    """Process every paper not yet in the checkpoint (or only the next `limit` ones)."""
    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    email = os.environ.get("OPENALEX_EMAIL", "").strip()
    if not api_key:
        sys.exit("OPENALEX_API_KEY is missing from .env (see .env.example)")

    papers = pd.read_parquet(PAPERS_PATH, columns=["paper_id", "title"])
    done = load_processed_ids(RAW_JSONL)
    todo = papers[~papers["paper_id"].isin(done)]
    if limit is not None:
        todo = todo.head(limit)
    print(f"{len(done):,} papers already processed, {len(todo):,} to do in this run "
          f"(batch size {batch_size})")

    ENRICHED_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAlexClient(api_key, email)
    started = time.monotonic()
    n_written = 0
    try:
        with RAW_JSONL.open("a", encoding="utf-8") as out:
            for start in range(0, len(todo), batch_size):
                if client.budget_is_low():
                    raise BudgetExhausted(
                        f"only ${client.budget_remaining_usd:.4f} of ${client.budget_limit_usd:.2f} left today")
                batch = todo.iloc[start:start + batch_size]
                for record in process_batch(client, batch):
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    n_written += 1
                out.flush()
                print(f"  {n_written:,}/{len(todo):,} papers | requests {dict(client.request_counts)} | "
                      f"spent ${client.spent_usd:.3f} | budget left ${client.budget_remaining_usd}")
    except BudgetExhausted as reason:
        print(f"\nStopping cleanly: {reason}. Rerun after midnight UTC to resume.")

    minutes = (time.monotonic() - started) / 60
    print(f"\nThis run: {n_written:,} papers in {minutes:.1f} min, "
          f"requests {dict(client.request_counts)}, spent ${client.spent_usd:.4f}")
    if n_written:
        n_requests = sum(client.request_counts.values())
        cost_per_paper = client.spent_usd / n_written
        remaining = len(papers) - len(load_processed_ids(RAW_JSONL))
        usable_per_day = (client.budget_limit_usd or 1.0) * (1 - BUDGET_STOP_FRACTION)
        print(f"Cost per request ${client.spent_usd / max(n_requests, 1):.4f}, "
              f"requests per paper {n_requests / n_written:.2f}, cost per paper ${cost_per_paper:.5f}")
        print(f"Estimate for all {len(papers):,} papers: ${cost_per_paper * len(papers):.2f} "
              f"({cost_per_paper * len(papers) / usable_per_day:.1f} days at ${usable_per_day:.2f}/day); "
              f"for the {remaining:,} still to do: ${cost_per_paper * remaining:.2f}")
    report_checkpoint()


def report_checkpoint(n_examples: int = 5) -> None:
    """Match rate, score distribution of failures and a few unmatched examples, over the whole jsonl."""
    if not RAW_JSONL.exists():
        print("No checkpoint yet.")
        return
    records = pd.read_json(RAW_JSONL, lines=True).drop_duplicates("paper_id", keep="last")
    matched = records["status"] == "matched"
    print(f"\nCheckpoint: {len(records):,} papers, matched {matched.sum():,} ({matched.mean():.1%}); "
          f"found by batch {(matched & (records['stage'] == 'batch')).sum():,}, "
          f"by fallback {(matched & (records['stage'] == 'fallback')).sum():,}")
    failures = records[~matched]
    if failures.empty:
        return
    bins = pd.cut(failures["score"], bins=[-1, 50, 70, 80, 85, 89.99], labels=["<50", "50-70", "70-80", "80-85", "85-90"])
    print("Best-candidate score of unmatched papers:", bins.value_counts().sort_index().to_dict())
    print("Unmatched examples (our title  ->  best OpenAlex candidate):")
    for row in failures.head(n_examples).itertuples():
        print(f"  [{row.paper_id}] score {row.score}\n      ours: {row.title[:110]}\n      best: {str(row.best_candidate_title)[:110]}")


# --------------------------------------------------------------------------- #
# Finalize: jsonl -> flat parquet
# --------------------------------------------------------------------------- #
def flatten_work(record: dict) -> dict:
    """Turn one checkpoint record into one flat row (nulls when unmatched)."""
    work = record.get("work") or {}
    source = (work.get("primary_location") or {}).get("source") or {}
    topic = work.get("primary_topic") or {}
    authors = [a.get("author") or {} for a in work.get("authorships") or []]

    def short_id(url: str | None) -> str | None:
        return url.rsplit("/", 1)[-1] if url else None

    return {
        "paper_id": record["paper_id"],
        "match_status": record["status"],
        "match_score": record["score"],
        "match_stage": record["stage"],
        "openalex_id": short_id(work.get("id")),
        "doi": work.get("doi"),
        "openalex_title": work.get("display_name"),
        "publication_year": work.get("publication_year"),
        "doc_type": work.get("type"),
        "cited_by_count": work.get("cited_by_count"),
        "is_retracted": work.get("is_retracted"),
        "author_ids": [short_id(a.get("id")) for a in authors],
        "author_names": [a.get("display_name") for a in authors],
        "venue": source.get("display_name"),
        "venue_type": source.get("type"),
        "domain_id": short_id((topic.get("domain") or {}).get("id")),
        "domain": (topic.get("domain") or {}).get("display_name"),
        "field_id": short_id((topic.get("field") or {}).get("id")),
        "field": (topic.get("field") or {}).get("display_name"),
        "subfield_id": short_id((topic.get("subfield") or {}).get("id")),
        "subfield": (topic.get("subfield") or {}).get("display_name"),
        "topic_id": short_id(topic.get("id")),
        "topic": topic.get("display_name"),
        "referenced_works": [short_id(w) for w in work.get("referenced_works") or []],
    }


def finalize() -> None:
    """Write data/enriched/openalex.parquet: one row per processed paper_id."""
    if not RAW_JSONL.exists():
        sys.exit(f"{RAW_JSONL} does not exist: run the enrichment first")
    latest: dict[int, dict] = {}
    with RAW_JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                latest[record["paper_id"]] = record  # the last line wins if a paper appears twice
    table = pd.DataFrame([flatten_work(r) for r in latest.values()]).sort_values("paper_id", ignore_index=True)
    table["publication_year"] = table["publication_year"].astype("Int16")
    table["cited_by_count"] = table["cited_by_count"].astype("Int32")
    table["is_retracted"] = table["is_retracted"].astype("boolean")
    table.to_parquet(FINAL_PARQUET, index=False)
    n_total = len(pd.read_parquet(PAPERS_PATH, columns=["paper_id"]))
    print(f"Saved {len(table):,} rows ({len(table) / n_total:.1%} of {n_total:,} papers) "
          f"-> {FINAL_PARQUET.relative_to(REPO_ROOT)}")
    print(f"Matched {(table['match_status'] == 'matched').sum():,}; "
          f"with year {table['publication_year'].notna().sum():,}, "
          f"with topic {table['topic_id'].notna().sum():,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="process only the next N unprocessed papers")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="titles per OR-search")
    parser.add_argument("--finalize", action="store_true", help="convert the jsonl checkpoint to parquet and exit")
    args = parser.parse_args()
    if args.finalize:
        finalize()
    else:
        run_enrichment(args.limit, args.batch_size)


if __name__ == "__main__":
    main()
