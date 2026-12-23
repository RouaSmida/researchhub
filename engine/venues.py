"""Venue quality: CORE conference ranks and SCImago (SJR) journal quartiles, matched to OpenAlex venues.

This is an EXTERNAL signal about where a paper was published, not a judgement of the paper:
a ranked venue says how the community rates the conference or journal today, and papers without
a rank simply show nothing.

Sources (data/external/, see its README for the citations)
    CORE  ICORE2026 conference ranking (portal.core.edu.au/conf-ranks): A*, A, B, C
    SJR   SCImago Journal Rank, latest year (scimagojr.com): best quartile Q1-Q4

Matching (pipeline/build_venue_ranks.py)
    journals    : ISSN first (any of the OpenAlex source's ISSNs in the SJR "Issn" list), else the
                  exact normalised title
    conferences : names are compared on their distinctive words (name_key: no "ACM", "IEEE", "SIGxxx",
                  "International Conference", acronyms or ordinals), with rapidfuzz token_sort_ratio:
                  (1) an acronym of the OpenAlex name equal to the CORE acronym (spaces and punctuation
                      ignored) AND similarity >= ACRONYM_NAME_MIN or one name's words contained in the
                      other's (a shared acronym alone, like two different "ICICS", is not enough), or
                  (2) similarity >= NAME_MIN, or
                  (3) every distinctive word of the OpenAlex name (at least 3) is in the CORE name and they
                      cover >= SUBSET_MIN_SHARE of it ("Neural Information Processing Systems" in
                      "Advances in Neural Information Processing Systems").
                  Ties go to the closer full title. Every CORE row is a candidate, ranked or not, so a
                  venue CORE lists as unranked gets no rank rather than a wrong ranked neighbour's.
                  Workshops, companions, extended abstracts, posters and demos match only a CORE venue
                  with the same word: they do not inherit the main conference's rank.

Tiers (for the "venue rank >= ..." filter): the two scales are put side by side as an
approximation, tier 1 = A* or Q1, 2 = A or Q2, 3 = B or Q3, 4 = C or Q4.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from engine.data import PROCESSED_DIR

VENUE_RANKS_PATH = PROCESSED_DIR / "venue_ranks.parquet"
CONFERENCE_RANKS = ("A*", "A", "B", "C")
JOURNAL_RANKS = ("Q1", "Q2", "Q3", "Q4")
TIER = {"A*": 1, "Q1": 1, "A": 2, "Q2": 2, "B": 3, "Q3": 3, "C": 4, "Q4": 4}
NAME_MIN = 92
ACRONYM_NAME_MIN = 80
SUBSET_MIN_WORDS = 3
SUBSET_MIN_SHARE = 0.6
SATELLITE = re.compile(r"\b(workshops?|companion|extended abstracts?|adjunct|posters?|demos?|doctoral|student)\b", re.I)

# Words that differ between the two catalogues without changing the venue.
NOISE_WORDS = {
    "acm", "ieee", "sig", "proceedings", "proceeding", "of", "the", "on", "in", "and", "for", "annual",
    "international", "intl", "conference", "conf", "symposium", "meeting", "computer", "society",
    "cvf", "usenix", "aaai", "a", "an",
}
ORDINAL = re.compile(r"^\d+(st|nd|rd|th)?$")
# ACM special interest groups (SIGPLAN, SIGMOD...) are dropped, but not English words that start with "sig".
SIG_WORDS = {"signal", "signals", "signature", "signatures", "significance", "significant", "sigma"}
ACRONYM_IN_PARENS = re.compile(r"\(([^()]{2,20})\)")
CAPITAL_WORD = re.compile(r"^[A-Z][A-Z0-9&+\-]{1,14}$")


def ascii_fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def normalise_title(name: str) -> str:
    """Lower case, accents and punctuation removed, & -> and, parenthesised parts dropped."""
    text = ascii_fold(str(name)).lower().replace("&", " and ")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return " ".join(text.split())


def is_sig_group(word: str) -> bool:
    return word.startswith("sig") and word not in SIG_WORDS


def name_key(name: str) -> str:
    """The distinctive words of a venue name, for fuzzy matching across catalogues."""
    drop = {acronym.lower() for acronym in acronyms(name)}
    words = [w for w in normalise_title(name).split()
             if w not in NOISE_WORDS and w not in drop and not is_sig_group(w) and not ORDINAL.match(w)]
    return " ".join(words)


def satellite_words(name: str) -> set[str]:
    """Words marking an event around a conference (workshop, companion, extended abstracts...)."""
    return {word.lower() for word in SATELLITE.findall(str(name))}


def kind_word(name: str) -> str | None:
    """'conference', 'symposium', 'workshop' or 'congress': what kind of event the name says it is."""
    found = re.search(r"\b(conference|symposium|workshop|congress)\b", normalise_title(name))
    return found.group(1) if found else None


def name_match(openalex_name: str, core_name: str, openalex_key: str, core_key: str) -> tuple[bool, float, str]:
    """(match, score, rule) for two venue names, without acronyms (rules 2 and 3 of the module docstring).

    Keys of fewer than 3 words ("applied computing") are ambiguous: they must be identical AND the
    names must name the same kind of event (symposium vs conference).
    """
    from rapidfuzz import fuzz

    score = fuzz.token_sort_ratio(openalex_key, core_key)
    ours, theirs = set(openalex_key.split()), set(core_key.split())
    if len(ours) < SUBSET_MIN_WORDS:
        same = score == 100 and kind_word(openalex_name) == kind_word(core_name)
        return same, score, "name" if same else ""
    if score >= NAME_MIN:
        return True, score, "name"
    if ours <= theirs and len(ours) / len(theirs) >= SUBSET_MIN_SHARE:
        return True, score, "name-subset"
    return False, score, ""


def match_conference(name: str, core: pd.DataFrame) -> dict | None:
    """The best CORE row for an OpenAlex conference name, or None.

    core: every CORE row (title, acronym, key, rank), ranked or not, so a venue that CORE lists as
    unranked is matched to that row and gets no rank, instead of a wrong ranked neighbour.
    """
    from rapidfuzz import fuzz

    key = name_key(name)
    extra = satellite_words(name)

    def satellite_mismatch(core_title: str) -> bool:
        return bool(extra - satellite_words(core_title))

    def result(row, method: str, score: float) -> dict:
        return {"rank": row.rank, "matched_title": row.title, "acronym": row.acronym, "method": method,
                "score": round(score, 1)}

    wanted = {acronym_key(acronym) for acronym in acronyms(name)}
    for row in core[core["acronym"].map(acronym_key).isin(wanted)].itertuples():
        if satellite_mismatch(row.title):
            continue
        if not key and len(acronym_key(row.acronym)) >= 4:
            return result(row, "acronym", 100.0)          # the name is only the acronym: "ACM SIGCOMM Conference"
        score = fuzz.token_sort_ratio(key, row.key)
        ours, theirs = set(key.split()), set(row.key.split())
        if key and (score >= ACRONYM_NAME_MIN or ours <= theirs or theirs <= ours):
            return result(row, "acronym+name", score)
    if not key:
        return None
    best, best_order = None, None
    for row in core.itertuples():
        if satellite_mismatch(row.title):
            continue
        matched, score, rule = name_match(name, row.title, key, row.key)
        order = (score, fuzz.token_sort_ratio(normalise_title(name), normalise_title(row.title)))
        if matched and (best_order is None or order > best_order):
            best, best_order = result(row, rule, score), order
    return best


def acronyms(name: str) -> set[str]:
    """Candidate acronyms in an OpenAlex venue name: "(SIGIR)" and capitalised words like "CHI"."""
    found = {match.strip().upper() for match in ACRONYM_IN_PARENS.findall(str(name))}
    words = re.split(r"[\s/,:]+", re.sub(r"\([^)]*\)", " ", str(name)))
    found |= {word.upper() for word in words if CAPITAL_WORD.match(word) and word.upper() not in {"ACM", "IEEE", "CVF"}}
    return found


def acronym_key(value: str) -> str:
    """'ACM MM' -> 'ACMMM', 'K-CAP' -> 'KCAP': acronyms compared without spaces or punctuation."""
    return re.sub(r"[^A-Z0-9*]", "", str(value).upper())


def normalise_issn(value: str) -> str:
    return re.sub(r"[^0-9X]", "", str(value).upper())


def rank_label(rank: str) -> str:
    """'A*' -> 'an A* conference', 'Q1' -> 'a Q1 journal' (for the explanation sentence)."""
    if rank in JOURNAL_RANKS:
        return f"a {rank} journal"
    article = "an" if rank in ("A*", "A") else "a"
    return f"{article} {rank} conference"


def load_venue_ranks(path: Path = VENUE_RANKS_PATH) -> pd.DataFrame | None:
    """paper_id -> venue_rank, venue_rank_source (only ranked papers), or None before the build."""
    if not path.exists():
        return None
    return pd.read_parquet(path, columns=["paper_id", "venue_rank", "venue_rank_source"]).set_index("paper_id")
