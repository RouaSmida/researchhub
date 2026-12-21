"""Parse the raw CiteULike-a files into clean tables saved as parquet.

Input : data/raw/citeulike-a/  (users.dat, raw-data.csv, tags.dat, item-tag.dat, citations.dat)
Output: data/processed/        (papers, interactions, tags, item_tags, citations .parquet)

Verified file formats (see the stage 1 notes):
- All .dat files are ASCII with CRLF line endings and no final newline.
- users.dat, item-tag.dat, citations.dat: line i describes entity i (0-based).
  The first number on each line is a COUNT, followed by that many 0-based ids.
- tags.dat: one tag per line; tag_id = 0-based line number.
- raw-data.csv: columns doc.id, title, citeulike.id, raw.title, raw.abstract.
  doc.id is 1-BASED, so paper_id = doc.id - 1. The file is mostly UTF-8 but contains
  overlong NUL bytes (C0 80), a few invalid bytes and double-encoded "mojibake"
  (UTF-8 read as cp1252 or latin-1, e.g. "Genome\u00e2\u0080\u0090wide" for "Genome‐wide"),
  repaired with ftfy.
- citations.dat is SYMMETRIC: every link a-b is listed on line a and on line b, so the
  direction (who cites whom) is not recoverable. It also contains 96 self-loops.

Run from the repository root:  python pipeline/load_raw.py
"""

from __future__ import annotations

import csv
import html
import io
import re
from pathlib import Path

import ftfy
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "citeulike-a"
OUT_DIR = REPO_ROOT / "data" / "processed"

# Published statistics (Wang, Chen & Li 2013; repeated in docs/PLAN.md).
PUBLISHED = {
    "users": 5_551,
    "papers": 16_980,
    "interactions": 204_986,
    "tags": 46_391,
    "citations": 44_709,
}


# --------------------------------------------------------------------------- #
# Generic readers
# --------------------------------------------------------------------------- #
def read_lines(path: Path) -> list[str]:
    """Return the lines of an ASCII .dat file (handles CRLF and a missing final newline)."""
    return path.read_text(encoding="ascii").splitlines()


def read_count_prefixed_lists(path: Path) -> list[list[int]]:
    """Parse a file where each line is '<count> id_1 ... id_count'.

    Returns one list of ids per line. Raises if a count does not match the number of ids,
    so a format surprise fails loudly instead of silently corrupting the data.
    """
    rows: list[list[int]] = []
    for line_number, line in enumerate(read_lines(path)):
        numbers = [int(token) for token in line.split()]
        declared_count, ids = numbers[0], numbers[1:]
        if declared_count != len(ids):
            raise ValueError(
                f"{path.name} line {line_number}: declares {declared_count} ids, found {len(ids)}"
            )
        rows.append(ids)
    return rows


def lists_to_pairs(rows: list[list[int]], left: str, right: str) -> pd.DataFrame:
    """Turn 'row index -> list of ids' into a long two-column DataFrame."""
    left_ids = [row_index for row_index, ids in enumerate(rows) for _ in ids]
    right_ids = [item for ids in rows for item in ids]
    return pd.DataFrame({left: left_ids, right: right_ids}, dtype="int32")


# --------------------------------------------------------------------------- #
# Text cleaning for raw-data.csv
# --------------------------------------------------------------------------- #
BIBTEX_BRACES = re.compile(r"\{([^{}]*)\}")  # "{T}he" -> "The" (BibTeX case protection)
WHITESPACE = re.compile(r"\s+")
BIBTEX_ESCAPED_MOJIBAKE = re.compile(r"\{?\\\^a\}?(?=[\u0080-\u009f])")  # "{\^a}" + C1 control char

# ftfy undoes mojibake, including the "sloppy" latin-1 variant with C1 control characters that a
# plain cp1252 round-trip cannot handle. Curly quotes are kept as they are (uncurl_quotes=False):
# they are not errors, and straightening them would change thousands of abstracts for nothing.
FTFY_CONFIG = ftfy.TextFixerConfig(uncurl_quotes=False)


# HTML and publisher markup. Only KNOWN tag names are removed, because "<" and ">" are also used in
# real sentences of this dataset ("(p <0.05 ... >", "<w(t1), w(t2)>"). Attributes must look like
# attributes for the one-letter tags, so "a <b and c> d" is never mistaken for a tag.
INLINE_NAMES = ("em|strong|span|font|su[bp]|small|big|italic|bold|it|tt|cite|code|tex|tex-math|latex|ext-link|"
                "inline-formula|named-content|st1:[\\w-]+|o:[\\w-]+")
BLOCK_NAMES = ("br|hr|li|ul|ol|dl|dt|dd|div|img|td|th|tr|table|tbody|thead|blockquote|center|h[1-6]|html|head|body|"
               "meta|link|pre|title|sec|para|simplepara|figure|caption|captionnumber|captioncontent")
ATTRIBUTES = r"(?:\s+[\w:-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s<>]+))*"
HTML_COMMENT = re.compile(r"<\s*/?\s*!--.*?--\s*/?>", re.DOTALL)
INLINE_TAG = re.compile(rf"<\s*/?\s*(?:(?:{INLINE_NAMES})(?:\s[^<>]*)?|[abisu]{ATTRIBUTES})\s*/?\s*>", re.IGNORECASE)
BLOCK_TAG = re.compile(rf"<\s*/?\s*(?:(?:{BLOCK_NAMES})(?:\s[^<>]*)?|p{ATTRIBUTES})\s*/?\s*>", re.IGNORECASE)

# Entities of old publisher character sets (ISO 8879), which html.unescape does not know.
GREEK = dict(zip("a b g d e z ee th i k l m n x o p r s t u ph kh ps oh".split(), "αβγδεζηθικλμνξοπρστυφχψω"))
PUBLISHER_ENTITIES = {f"&{name}gr;": letter for name, letter in GREEK.items()}
PUBLISHER_ENTITIES |= {f"&{name.upper()}gr;": letter.upper() for name, letter in GREEK.items()}
PUBLISHER_ENTITIES |= {"&phis;": "φ", "&percent;": "%", "&dbond;": "="}
PUBLISHER_ENTITY = re.compile("|".join(re.escape(name) for name in PUBLISHER_ENTITIES))


def strip_html(text: str) -> str:
    """Decode HTML entities and remove HTML tags.

    Entities first: "&lt;br&gt;" becomes a tag that must go too. Some texts were escaped twice
    ("&amp;#8211;"), so decoding repeats until nothing changes. Block tags (<br>, <p>) separate words
    and become a space; inline tags (<i>, <sub>) can sit inside a word ("H<sub>2</sub>O") and leave nothing.
    """
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    text = PUBLISHER_ENTITY.sub(lambda match: PUBLISHER_ENTITIES[match.group()], text)
    text = HTML_COMMENT.sub(" ", text)
    return INLINE_TAG.sub("", BLOCK_TAG.sub(" ", text))


def clean_text(text: str) -> str:
    """Normalise one title or abstract: encoding repairs, HTML, braces, spaces."""
    text = text.replace("\x00", "").replace("�", "")
    # CiteULike sometimes turned the "â" of a mojibake run into the BibTeX escape "{\\^a}"
    # ("protein\\^a€“protein"); undo the escape so ftfy can see and repair the whole run.
    text = BIBTEX_ESCAPED_MOJIBAKE.sub("â", text)
    text = ftfy.fix_text(text, FTFY_CONFIG)
    text = BIBTEX_BRACES.sub(r"\1", text)  # before the entities: "{&}#8211;" hides one
    text = strip_html(text)
    return WHITESPACE.sub(" ", text).strip()


def load_papers() -> pd.DataFrame:
    """Parse raw-data.csv into papers(paper_id, citeulike_id, title, abstract).

    The bytes C0 80 (an invalid "overlong" encoding of NUL, often where a PDF ligature
    such as "fi" was lost) are removed before decoding; any other invalid byte becomes
    U+FFFD and is then dropped by clean_text.
    """
    raw_bytes = (RAW_DIR / "raw-data.csv").read_bytes()
    n_overlong_nul = raw_bytes.count(b"\xc0\x80")
    text = raw_bytes.replace(b"\xc0\x80", b"").decode("utf-8", errors="replace")
    n_invalid = text.count("�")

    reader = csv.DictReader(io.StringIO(text, newline=""))
    records = []
    for row in reader:
        records.append(
            {
                "paper_id": int(row["doc.id"]) - 1,  # 1-based in the CSV -> 0-based everywhere
                # The CSV was written by R, which prints 500000 as "5e+05" (one row).
                "citeulike_id": int(float(row["citeulike.id"])),
                "title": clean_text(row["raw.title"]),
                "abstract": clean_text(row["raw.abstract"]),
            }
        )
    papers = pd.DataFrame.from_records(records)
    papers["paper_id"] = papers["paper_id"].astype("int32")

    print(f"  raw-data.csv: removed {n_overlong_nul:,} overlong NUL byte pairs, "
          f"dropped {n_invalid:,} invalid bytes")
    if not papers["paper_id"].equals(pd.Series(range(len(papers)), dtype="int32")):
        raise ValueError("doc.id is not the contiguous sequence 1..N")
    return papers


# --------------------------------------------------------------------------- #
# Table builders
# --------------------------------------------------------------------------- #
def load_interactions() -> pd.DataFrame:
    """users.dat -> interactions(user_id, paper_id); user_id is the 0-based line number."""
    return lists_to_pairs(read_count_prefixed_lists(RAW_DIR / "users.dat"), "user_id", "paper_id")


def load_tags() -> pd.DataFrame:
    """tags.dat -> tags(tag_id, tag); tag_id is the 0-based line number."""
    names = read_lines(RAW_DIR / "tags.dat")
    tags = pd.DataFrame({"tag_id": range(len(names)), "tag": names})
    tags["tag_id"] = tags["tag_id"].astype("int32")
    return tags


def load_item_tags() -> pd.DataFrame:
    """item-tag.dat -> item_tags(paper_id, tag_id). Tags aggregate ALL users (leakage risk)."""
    return lists_to_pairs(read_count_prefixed_lists(RAW_DIR / "item-tag.dat"), "paper_id", "tag_id")


def load_citations() -> tuple[pd.DataFrame, dict[str, int]]:
    """citations.dat -> undirected citation links(paper_a, paper_b) with paper_a < paper_b.

    The file lists every link from both ends, so direction is unknown: we keep one row
    per unordered pair and drop self-loops (a paper "citing" itself is a data error).
    """
    directed = lists_to_pairs(read_count_prefixed_lists(RAW_DIR / "citations.dat"), "src", "dst")
    is_self_loop = directed["src"] == directed["dst"]
    links = directed[~is_self_loop]
    pairs = pd.DataFrame(
        {
            "paper_a": links[["src", "dst"]].min(axis=1),
            "paper_b": links[["src", "dst"]].max(axis=1),
        }
    ).drop_duplicates().sort_values(["paper_a", "paper_b"], ignore_index=True)

    stats = {
        "listed_entries": len(directed),
        "self_loops": int(is_self_loop.sum()),
        "undirected_links": len(pairs),
    }
    return pairs.astype("int32"), stats


# --------------------------------------------------------------------------- #
# Checks and main
# --------------------------------------------------------------------------- #
def check(name: str, observed: int, expected: int) -> bool:
    """Print one observed-vs-published line and return whether they match."""
    status = "OK" if observed == expected else f"MISMATCH ({observed - expected:+,})"
    print(f"  {name:<14} observed {observed:>9,}   published {expected:>9,}   {status}")
    return observed == expected


def check_citations(stats: dict[str, int], n_undirected_links: int) -> None:
    """Reconcile our citation count with the published one instead of comparing them blindly.

    The published 44,709 is the number of listed entries divided by 2 (each link appears from both
    ends), which counts each of the 96 self-loops as half a link. Without self-loops, every link is
    listed exactly twice, so the distinct undirected links must equal (entries - self_loops) / 2.
    """
    published_rule_ok = stats["listed_entries"] / 2 == PUBLISHED["citations"]
    our_rule_ok = (stats["listed_entries"] - stats["self_loops"]) / 2 == n_undirected_links
    status = "OK" if published_rule_ok and our_rule_ok else "MISMATCH"
    print(f"  {'citations':<14} observed {n_undirected_links:>9,}   published {PUBLISHED['citations']:>9,}   {status}")
    print(f"                 published = {stats['listed_entries']:,} listed entries / 2 "
          f"(the {stats['self_loops']} self-loops count as half-links);")
    print(f"                 observed  = {n_undirected_links:,} distinct undirected links without self-loops "
          f"= ({stats['listed_entries']:,} - {stats['self_loops']}) / 2")


def main() -> None:
    """Parse every file, run sanity checks, save parquet tables and report the counts."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading from {RAW_DIR.relative_to(REPO_ROOT)}")

    papers = load_papers()
    interactions = load_interactions()
    tags = load_tags()
    item_tags = load_item_tags()
    citations, citation_stats = load_citations()

    # Index alignment check, using the example given in the dataset README:
    # paper 0 is linked to paper 2, whose title is "Exploring complex networks".
    assert papers.loc[2, "title"] == "Exploring complex networks", "0-/1-based id misalignment"
    assert interactions["paper_id"].max() < len(papers)
    assert item_tags["paper_id"].max() < len(papers)
    assert item_tags["tag_id"].max() < len(tags)
    assert not interactions.duplicated().any(), "duplicate user-paper pairs"

    tables = {
        "papers": papers,
        "interactions": interactions,
        "tags": tags,
        "item_tags": item_tags,
        "citations": citations,
    }
    for name, frame in tables.items():
        frame.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
        print(f"  saved {name:<13} {len(frame):>9,} rows -> data/processed/{name}.parquet")

    print("\nCounts vs published statistics")
    check("users", interactions["user_id"].nunique(), PUBLISHED["users"])
    check("papers", len(papers), PUBLISHED["papers"])
    check("interactions", len(interactions), PUBLISHED["interactions"])
    check("tags", len(tags), PUBLISHED["tags"])
    check_citations(citation_stats, len(citations))

    print("\nNotes")
    print(f"  - tags used by at least one paper: {item_tags['tag_id'].nunique():,} of {len(tags):,}")
    print(f"  - item-tag assignments: {len(item_tags):,}")

if __name__ == "__main__":
    main()
