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
   20 titles makes the matching ~20x cheaper than one request per paper (fallbacks aside).
2. For each title, every returned work is a candidate. Two acceptance rules, in this order:
   - main rule ("fuzzy"): the best candidate by rapidfuzz token_sort_ratio on normalised titles
     is accepted if its score is >= 90;
   - strict subtitle rule ("subtitle"): otherwise, a candidate is accepted if our normalised title
     is EXACTLY equal to its normalised title cut at the first colon. CiteULike often stores
     "Dynamic conditional random fields" where OpenAlex has "Dynamic conditional random fields:
     factorized probabilistic models for ...", which token_sort_ratio scores far below 90.
3. Fallback: titles that failed in the batch get one search of their own, with their words
   OR-ed (so a single differing word, a typo or a LaTeX remnant does not kill the match), and the
   same two rules ("fallback_fuzzy", or "subtitle").
4. Still nothing -> "unmatched", recorded with the best fuzzy candidate and its score.
The decision is stored as match_method: fuzzy | subtitle | fallback_fuzzy | unmatched.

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
    python pipeline/enrich_openalex.py                 # process everything (resumes; once per day)
    python pipeline/enrich_openalex.py --retry-unmatched   # re-search papers recorded as unmatched
    python pipeline/enrich_openalex.py --compare-batch-sizes 10 20 --limit 100
    python pipeline/enrich_openalex.py --budget        # show today's remaining budget (free call)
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
COMPARISON_LOG = ENRICHED_DIR / "batch_size_comparison.jsonl"

API_URL = "https://api.openalex.org/works"
SELECT_FIELDS = [
    "id", "doi", "display_name", "publication_year", "type", "cited_by_count", "is_retracted",
    "authorships", "primary_location", "primary_topic", "referenced_works",
]
MATCH_THRESHOLD = 90
DEFAULT_BATCH_SIZE = 20  # chosen by --compare-batch-sizes 10 20 (same match rate, ~30% cheaper)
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
    # Drop only the accents (combining marks); any other non-ASCII character, such as the
    # Unicode hyphen in "hypothesis‐driven", must become a word break, not vanish.
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    words = re.sub(r"[^0-9a-z]+", " ", without_accents.lower()).split()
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


def subtitle_candidate(title: str, candidates: list[dict]) -> dict | None:
    """Strict subtitle rule: a candidate whose title, cut at its first colon, equals ours exactly.

    Both sides are normalised (lowercase, no accents or punctuation). Only candidates whose title
    contains a colon qualify. Ties go to the most cited work.
    """
    target = normalize_title(title)
    if not target:
        return None
    matches = [
        work for work in candidates
        if ":" in (work.get("display_name") or "")
        and normalize_title(work["display_name"].split(":", 1)[0]) == target
    ]
    if not matches:
        return None
    return max(matches, key=lambda work: work.get("cited_by_count") or 0)


def choose_match(title: str, candidates: list[dict]) -> tuple[dict | None, float, str | None]:
    """Apply the two rules to one candidate list.

    Returns (work, fuzzy_score, rule) where rule is "fuzzy", "subtitle" or None (no acceptance;
    work is then the best fuzzy candidate, kept for the unmatched report).
    """
    work, score = best_candidate(title, candidates)
    if score >= MATCH_THRESHOLD:
        return work, score, "fuzzy"
    subtitle_work = subtitle_candidate(title, candidates)
    if subtitle_work is not None:
        subtitle_score = fuzz.token_sort_ratio(normalize_title(title), normalize_title(subtitle_work["display_name"]))
        return subtitle_work, subtitle_score, "subtitle"
    return work, score, None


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


def make_record(paper_id: int, title: str, work: dict | None, score: float, stage: str, method: str) -> dict:
    """One checkpoint line: the decision, the score and the full OpenAlex work if matched."""
    matched = method != "unmatched"
    return {
        "paper_id": int(paper_id),
        "title": title,
        "status": "matched" if matched else "unmatched",
        "match_method": method,  # fuzzy | subtitle | fallback_fuzzy | unmatched
        "score": round(float(score), 1),  # token_sort_ratio of the kept candidate
        "stage": stage,  # "batch" or "fallback": which query found the kept candidate
        "best_candidate_title": work.get("display_name") if work else None,
        "work": work if matched else None,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def match_one_title(client: OpenAlexClient, paper_id: int, title: str, batch_candidates: list[dict]) -> dict:
    """Decide one paper: rules on the batch candidates, then on its own fallback search."""
    work, score, rule = choose_match(title, batch_candidates)
    if rule is not None:
        return make_record(paper_id, title, work, score, "batch", rule)

    stage = "batch"
    if fallback_query(title):
        fallback_results = client.search_titles(fallback_query(title), FALLBACK_PER_PAGE, "fallback")
        fallback_work, fallback_score, fallback_rule = choose_match(title, fallback_results)
        if fallback_rule is not None:
            method = "fallback_fuzzy" if fallback_rule == "fuzzy" else "subtitle"
            return make_record(paper_id, title, fallback_work, fallback_score, "fallback", method)
        if fallback_score > score:
            work, score, stage = fallback_work, fallback_score, "fallback"
    return make_record(paper_id, title, work, score, stage, "unmatched")


def process_batch(client: OpenAlexClient, batch: pd.DataFrame) -> list[dict]:
    """Match one batch of papers: one OR-search, then a fallback search per failed title."""
    candidates = client.search_titles(batch_query(batch["title"].tolist()), BATCH_PER_PAGE, "batch")
    return [match_one_title(client, pid, title, candidates) for pid, title in zip(batch["paper_id"], batch["title"])]


def make_client() -> OpenAlexClient:
    """Build the client from .env (the key is never printed)."""
    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    email = os.environ.get("OPENALEX_EMAIL", "").strip()
    if not api_key:
        sys.exit("OPENALEX_API_KEY is missing from .env (see .env.example)")
    return OpenAlexClient(api_key, email)


def latest_records() -> dict[int, dict]:
    """{paper_id: record} from the checkpoint; the last line wins if a paper appears twice."""
    latest: dict[int, dict] = {}
    if RAW_JSONL.exists():
        with RAW_JSONL.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    latest[record["paper_id"]] = record
    return latest


def method_of(record: dict) -> str:
    """match_method of a record; records written before the subtitle rule existed are derived."""
    if "match_method" in record:
        return record["match_method"]
    if record["status"] != "matched":
        return "unmatched"
    return "fuzzy" if record["stage"] == "batch" else "fallback_fuzzy"


def enrich(client: OpenAlexClient, todo: pd.DataFrame, batch_size: int, write: bool = True) -> list[dict]:
    """Match `todo` in batches; append each batch to the checkpoint if `write`. Stops cleanly on budget."""
    ENRICHED_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    try:
        for start in range(0, len(todo), batch_size):
            if client.budget_is_low():
                raise BudgetExhausted(
                    f"only ${client.budget_remaining_usd:.4f} of ${client.budget_limit_usd:.2f} left today")
            batch_records = process_batch(client, todo.iloc[start:start + batch_size])
            records.extend(batch_records)
            if write:
                append_records(batch_records)
            print(f"  {len(records):,}/{len(todo):,} papers | requests {dict(client.request_counts)} | "
                  f"spent ${client.spent_usd:.3f} | budget left ${client.budget_remaining_usd}", flush=True)
    except BudgetExhausted as reason:
        print(f"\nStopping cleanly: {reason}. Rerun after midnight UTC to resume.")
    return records


def append_records(records: list[dict]) -> None:
    """Append records to the jsonl checkpoint and flush, so a crash loses at most one batch."""
    with RAW_JSONL.open("a", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def unmatched_with_changed_title(papers: pd.DataFrame, latest: dict[int, dict]) -> list[int]:
    """paper_ids whose last record is "unmatched" and whose title has changed since it was searched.

    Titles change when load_raw.py's text cleaning improves (e.g. the ftfy mojibake repair): a
    title that failed because of broken characters deserves a new search. Matched papers are kept.
    """
    current_titles = dict(zip(papers["paper_id"], papers["title"]))
    return sorted(
        paper_id for paper_id, record in latest.items()
        if method_of(record) == "unmatched" and record["title"] != current_titles.get(paper_id)
    )


def run_enrichment(limit: int | None, batch_size: int, retry_unmatched: bool = False) -> None:
    """Process every paper not yet in the checkpoint (or the next `limit`), or re-try unmatched ones."""
    papers = pd.read_parquet(PAPERS_PATH, columns=["paper_id", "title"])
    latest = latest_records()
    if retry_unmatched:
        unmatched_ids = [pid for pid, record in latest.items() if method_of(record) == "unmatched"]
        todo = papers[papers["paper_id"].isin(unmatched_ids)]
        print(f"Re-trying {len(todo):,} unmatched papers (new lines are appended; the last one wins)")
    else:
        stale_ids = unmatched_with_changed_title(papers, latest)
        # Stale papers first, so even a --limit run re-checks them before moving on.
        todo = pd.concat([
            papers[papers["paper_id"].isin(stale_ids)],
            papers[~papers["paper_id"].isin(latest.keys())],
        ])
        print(f"{len(latest):,} papers already processed ({len(stale_ids)} unmatched with a changed title "
              f"will be re-searched), {min(len(todo), limit or len(todo)):,} to do in this run "
              f"(batch size {batch_size})")
    if limit is not None:
        todo = todo.head(limit)

    client = make_client()
    started = time.monotonic()
    records = enrich(client, todo, batch_size)
    minutes = (time.monotonic() - started) / 60
    print(f"\nThis run: {len(records):,} papers in {minutes:.1f} min, "
          f"requests {dict(client.request_counts)}, spent ${client.spent_usd:.4f}")
    if records and not retry_unmatched:
        n_requests = sum(client.request_counts.values())
        cost_per_paper = client.spent_usd / len(records)
        remaining = len(papers) - len(latest_records())
        usable_per_day = (client.budget_limit_usd or 1.0) * (1 - BUDGET_STOP_FRACTION)
        print(f"Cost per request ${client.spent_usd / max(n_requests, 1):.4f}, "
              f"requests per paper {n_requests / len(records):.2f}, cost per paper ${cost_per_paper:.5f}")
        print(f"Estimate for the {remaining:,} papers still to do: ${cost_per_paper * remaining:.2f} "
              f"(~{cost_per_paper * remaining / usable_per_day:.1f} days at ${usable_per_day:.2f}/day)")
    report_checkpoint()


def compare_batch_sizes(sizes: list[int], n_papers: int) -> None:
    """Run every batch size on the SAME next n_papers unprocessed papers and compare cost and match rate.

    Nothing is written while comparing; at the end, the records of the chosen size are appended to
    the checkpoint, so the money spent on the winner is not wasted. Chosen size = the cheapest per
    matched paper among the sizes whose match rate is >= 95%.
    """
    papers = pd.read_parquet(PAPERS_PATH, columns=["paper_id", "title"])
    todo = papers[~papers["paper_id"].isin(latest_records().keys())].head(n_papers)
    print(f"Comparing batch sizes {sizes} on papers {todo['paper_id'].min()}..{todo['paper_id'].max()} "
          f"({len(todo)} papers)")
    results = {}
    for size in sizes:
        client = make_client()
        print(f"\n-- batch size {size}")
        records = enrich(client, todo, size, write=False)
        if len(records) < len(todo):
            sys.exit("budget ran out during the comparison; rerun tomorrow")
        methods = Counter(method_of(r) for r in records)
        n_matched = len(records) - methods["unmatched"]
        results[size] = {
            "records": records,
            "match_rate": n_matched / len(records),
            "requests": dict(client.request_counts),
            "cost": client.spent_usd,
            "cost_per_matched": client.spent_usd / max(n_matched, 1),
            "methods": dict(methods),
        }

    print(f"\n{'size':>4} {'match rate':>10} {'requests':>28} {'cost $':>8} {'$/matched paper':>16}  methods")
    for size, r in results.items():
        print(f"{size:>4} {r['match_rate']:>10.1%} {str(r['requests']):>28} {r['cost']:>8.4f} "
              f"{r['cost_per_matched']:>16.5f}  {r['methods']}")
    eligible = [size for size, r in results.items() if r["match_rate"] >= 0.95]
    if not eligible:
        print("No batch size reached a 95% match rate; nothing written.")
        return
    chosen = min(eligible, key=lambda size: results[size]["cost_per_matched"])
    append_records(results[chosen]["records"])
    summary = {
        "papers": [int(todo["paper_id"].min()), int(todo["paper_id"].max())],
        "chosen": chosen,
        "results": {size: {k: v for k, v in r.items() if k != "records"} for size, r in results.items()},
    }
    COMPARISON_LOG.parent.mkdir(parents=True, exist_ok=True)
    with COMPARISON_LOG.open("a", encoding="utf-8") as out:
        out.write(json.dumps(summary) + "\n")
    print(f"\nChosen batch size: {chosen} (cheapest per matched paper with match rate >= 95%). "
          f"Its {len(results[chosen]['records'])} records were added to the checkpoint.")


def show_budget() -> None:
    """Print today's budget from GET /rate-limit (this call is free)."""
    client = make_client()
    response = client.session.get("https://api.openalex.org/rate-limit", timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    limits = response.json()["rate_limit"]
    print(f"Daily budget ${limits['daily_budget_usd']}, used ${limits['daily_used_usd']}, "
          f"remaining ${limits['daily_remaining_usd']}; resets at {limits['resets_at']} "
          f"(in {limits['resets_in_seconds'] / 3600:.1f} h)")
    print(f"Checkpoint: {len(latest_records()):,} of 16,980 papers processed")


def report_checkpoint(n_examples: int = 5) -> None:
    """Match rate by method, score distribution of failures and unmatched examples, over the whole jsonl."""
    latest = latest_records()
    if not latest:
        print("No checkpoint yet.")
        return
    records = pd.DataFrame(latest.values())
    records["match_method"] = [method_of(r) for r in latest.values()]
    matched = records["match_method"] != "unmatched"
    print(f"\nCheckpoint: {len(records):,} papers, matched {matched.sum():,} ({matched.mean():.1%}); "
          f"by method {records['match_method'].value_counts().to_dict()}")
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
        "match_method": method_of(record),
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
    latest = latest_records()
    table = pd.DataFrame([flatten_work(r) for r in latest.values()]).sort_values("paper_id", ignore_index=True)
    table["publication_year"] = table["publication_year"].astype("Int16")
    table["cited_by_count"] = table["cited_by_count"].astype("Int32")
    table["is_retracted"] = table["is_retracted"].astype("boolean")
    table.to_parquet(FINAL_PARQUET, index=False)
    n_total = len(pd.read_parquet(PAPERS_PATH, columns=["paper_id"]))
    print(f"Saved {len(table):,} rows ({len(table) / n_total:.1%} of {n_total:,} papers) "
          f"-> {FINAL_PARQUET.relative_to(REPO_ROOT)}")
    print(f"By method {table['match_method'].value_counts().to_dict()}")
    print(f"Matched {(table['match_status'] == 'matched').sum():,}; "
          f"with year {table['publication_year'].notna().sum():,}, "
          f"with topic {table['topic_id'].notna().sum():,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="process only the next N unprocessed papers")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="titles per OR-search")
    parser.add_argument("--finalize", action="store_true", help="convert the jsonl checkpoint to parquet and exit")
    parser.add_argument("--retry-unmatched", action="store_true", help="re-search papers recorded as unmatched")
    parser.add_argument("--compare-batch-sizes", type=int, nargs="+", metavar="SIZE",
                        help="compare batch sizes on the next --limit papers (default 100)")
    parser.add_argument("--budget", action="store_true", help="show today's remaining budget (free call)")
    args = parser.parse_args()
    if args.finalize:
        finalize()
    elif args.budget:
        show_budget()
    elif args.compare_batch_sizes:
        compare_batch_sizes(args.compare_batch_sizes, args.limit or 100)
    else:
        run_enrichment(args.limit, args.batch_size, args.retry_unmatched)


if __name__ == "__main__":
    main()
