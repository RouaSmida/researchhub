"""Load CiteULike-a and its OpenAlex enrichment into PostgreSQL.

Idempotent: every step is an upsert (INSERT ... ON CONFLICT), so rerunning updates rows in place
and never duplicates them; the derived link tables (paper_authors, OpenAlex citations) are
replaced inside the same transaction. Portal data (saves, votes, tags, sign-ups) is never touched.
Fast: rows are streamed with COPY into temporary tables, then upserted in one statement each.

- taxonomy_nodes : both topic sources. k-means: 12 fields -> 60 subfields. OpenAlex: domain ->
                   field -> subfield -> topic (external_id = the OpenAlex id number, T123 -> 123).
- papers         : id = engine paper_id, title, abstract, citeulike_id; the engine topic (a subfield
                   node of the CURRENT source) with topic_source "openalex" | "inferred" | "kmeans";
                   OpenAlex metadata: year, venue, venue_type, doc_type, cited_by, is_retracted,
                   openalex_id, doi and the OpenAlex fine topic node (NULL when not matched).
- authors, paper_authors : OpenAlex authors (unique openalex_id), author order kept in position.
- papers.venue_rank, venue_rank_source : CORE / SCImago venue quality from
                   data/processed/venue_ranks.parquet (pipeline/build_venue_ranks.py); NULL when unranked.
- citations      : directed (citing -> cited) links between dataset papers, from
                   artifacts/citations_directed.parquet (pipeline/build_openalex.py).
- users          : one demo account per dataset user, id = dataset user index,
                   email demo{user_id}@researchhub.local. They all share ONE bcrypt hash of
                   DEMO_PASSWORD (.env), computed once, so seeding takes seconds instead of
                   5,551 x 0.2 s of hashing. Plus one admin account (ADMIN_EMAIL / ADMIN_PASSWORD).
- tags, paper_tags : the CiteULike-a tags (tags.dat, item-tag.dat), for display and search only.
- interactions_original : every (user, paper) with its frozen split label.

The OpenAlex steps are skipped (with a message) if data/enriched/openalex.parquet is missing.

Run from the repository root, after `alembic upgrade head`:
    python pipeline/seed_db.py                      # DATABASE_URL from .env
    python pipeline/seed_db.py --database-url ...   # another database (the tests use this)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import bcrypt
import pandas as pd
import psycopg
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine.data import N_USERS, PROCESSED_DIR, REPO_ROOT, load_papers, load_split  # noqa: E402
from engine.metadata import load_directed_citations  # noqa: E402
from engine.venues import load_venue_ranks  # noqa: E402
from engine.topics import KMEANS_PATH, NO_TOPIC, OPENALEX_PATH, TopicAssignment, load_topic_assignment  # noqa: E402

SPLIT_NAMES = ("train", "val", "test", "cold_test")
DEMO_EMAIL = "demo{user_id}@researchhub.local"
BCRYPT_ROUNDS = 12


def psycopg_url(sqlalchemy_url: str) -> str:
    """postgresql+psycopg://... (SQLAlchemy) -> postgresql://... (psycopg)."""
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


def copy_rows(cursor: psycopg.Cursor, table: str, columns: list[str], rows) -> None:
    with cursor.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)


def upsert_node(cursor: psycopg.Cursor, name: str, level: str, parent: int | None, source: str, external_id: int) -> int:
    """One taxonomy node, inserted or updated in place; returns its id."""
    cursor.execute(
        """INSERT INTO taxonomy_nodes (name, level, parent_id, source, external_id)
           VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (source, level, external_id) DO UPDATE SET name = EXCLUDED.name, parent_id = EXCLUDED.parent_id
           RETURNING id""", (name, level, parent, source, external_id))
    return cursor.fetchone()[0]


def seed_two_level(cursor: psycopg.Cursor, topics: TopicAssignment) -> dict[int, int]:
    """Fields and subfields of a TopicAssignment; returns {topic_id: subfield node id}."""
    field_node = {parent: upsert_node(cursor, topics.parent_names.get(parent, f"field {parent}"), "field", None,
                                      topics.source, parent)
                  for parent in sorted(set(topics.topic_parent.values()))}
    return {topic: upsert_node(cursor, topics.topic_name(topic), "subfield", field_node[parent], topics.source, topic)
            for topic, parent in sorted(topics.topic_parent.items())}


def openalex_id_number(value) -> int | None:
    """'T10181' -> 10181, '1702' -> 1702, None -> None."""
    return int(str(value).lstrip("T")) if isinstance(value, str) and value else None


def seed_openalex_taxonomy(cursor: psycopg.Cursor, enriched: pd.DataFrame) -> tuple[dict[int, int], dict[int, int]]:
    """domain -> field -> subfield -> topic from the enrichment; returns ({subfield id: node}, {topic id: node})."""
    tree = enriched.dropna(subset=["topic_id"]).drop_duplicates("topic_id")
    nodes: dict[tuple[str, int], int] = {}
    for level, parent_level in (("domain", None), ("field", "domain"), ("subfield", "field"), ("topic", "subfield")):
        for row in tree.drop_duplicates(f"{level}_id").sort_values(f"{level}_id").itertuples(index=False):
            external = openalex_id_number(getattr(row, f"{level}_id"))
            parent = nodes[(parent_level, openalex_id_number(getattr(row, f"{parent_level}_id")))] if parent_level else None
            nodes[(level, external)] = upsert_node(cursor, getattr(row, level), level, parent, "openalex", external)
    count = Counter(level for level, _ in nodes)
    print(f"taxonomy_nodes (openalex): {count['domain']} domains, {count['field']} fields, "
          f"{count['subfield']} subfields, {count['topic']} topics")
    subfields = {external: node for (level, external), node in nodes.items() if level == "subfield"}
    fine = {external: node for (level, external), node in nodes.items() if level == "topic"}
    return subfields, fine


def seed_taxonomy(cursor: psycopg.Cursor, enriched: pd.DataFrame | None):
    """Both sources' trees; returns ({engine topic_id: node id} of the CURRENT source, topics, {fine topic: node})."""
    topics = load_topic_assignment()
    kmeans_nodes = seed_two_level(cursor, TopicAssignment.from_json(KMEANS_PATH))
    print(f"taxonomy_nodes (kmeans): {len(kmeans_nodes)} subfields")
    fine_nodes: dict[int, int] = {}
    if enriched is not None:
        openalex_nodes, fine_nodes = seed_openalex_taxonomy(cursor, enriched)
    topic_node = kmeans_nodes if topics.source == "kmeans" else openalex_nodes
    print(f"engine topics: source {topics.source}")
    return topic_node, topics, fine_nodes


def seed_papers(cursor: psycopg.Cursor, topic_node: dict[int, int], topics: TopicAssignment,
                enriched: pd.DataFrame | None, fine_nodes: dict[int, int]) -> None:
    """Papers with their engine topic and, when enriched, the OpenAlex metadata."""
    papers = load_papers()
    meta = enriched.set_index("paper_id") if enriched is not None else pd.DataFrame()

    def value(paper_id: int, column: str):
        if column not in meta or paper_id not in meta.index:
            return None
        cell = meta.at[paper_id, column]
        return None if pd.isna(cell) else cell

    def topic_source(paper_id: int) -> str | None:
        if topics.paper_topic[paper_id] == NO_TOPIC:
            return None
        if topics.source == "kmeans":
            return "kmeans"
        return "inferred" if topics.inferred is not None and topics.inferred[paper_id] else "openalex"

    columns = ["id", "citeulike_id", "title", "abstract", "topic", "topic_source", "year", "venue", "venue_type",
               "doc_type", "cited_by", "is_retracted", "openalex_id", "doi", "fine_topic"]
    cursor.execute("""CREATE TEMP TABLE papers_in (id int, citeulike_id int, title text, abstract text, topic int,
                      topic_source text, year smallint, venue text, venue_type text, doc_type text, cited_by int,
                      is_retracted boolean, openalex_id text, doi text, fine_topic int) ON COMMIT DROP""")
    rows = []
    for p in papers.itertuples(index=False):
        paper_id = int(p.paper_id)
        engine_topic = int(topics.paper_topic[paper_id])
        year, cited_by, retracted = value(paper_id, "publication_year"), value(paper_id, "cited_by_count"), value(paper_id, "is_retracted")
        rows.append((paper_id, int(p.citeulike_id), p.title, p.abstract or None, topic_node.get(engine_topic),
                     topic_source(paper_id), None if year is None else int(year), value(paper_id, "venue"),
                     value(paper_id, "venue_type"), value(paper_id, "doc_type"), None if cited_by is None else int(cited_by),
                     None if retracted is None else bool(retracted), value(paper_id, "openalex_id"), value(paper_id, "doi"),
                     fine_nodes.get(openalex_id_number(value(paper_id, "topic_id")))))
    copy_rows(cursor, "papers_in", columns, rows)
    cursor.execute("""
        INSERT INTO papers (id, citeulike_id, title, abstract, taxonomy_topic_id, topic_source, year, venue, venue_type,
                            doc_type, cited_by, is_retracted, openalex_id, doi, openalex_topic_node_id)
        SELECT id, citeulike_id, title, abstract, topic, topic_source, year, venue, venue_type, doc_type, cited_by,
               is_retracted, openalex_id, doi, fine_topic FROM papers_in
        ON CONFLICT (id) DO UPDATE SET citeulike_id = EXCLUDED.citeulike_id, title = EXCLUDED.title,
            abstract = EXCLUDED.abstract, taxonomy_topic_id = EXCLUDED.taxonomy_topic_id,
            topic_source = EXCLUDED.topic_source, year = EXCLUDED.year, venue = EXCLUDED.venue,
            venue_type = EXCLUDED.venue_type, doc_type = EXCLUDED.doc_type, cited_by = EXCLUDED.cited_by,
            is_retracted = EXCLUDED.is_retracted, openalex_id = EXCLUDED.openalex_id, doi = EXCLUDED.doi,
            openalex_topic_node_id = EXCLUDED.openalex_topic_node_id""")
    with_year = sum(row[6] is not None for row in rows)
    print(f"papers: {len(papers):,} upserted ({with_year:,} with an OpenAlex year)")


def seed_venue_ranks(cursor: psycopg.Cursor) -> None:
    """Set papers.venue_rank / venue_rank_source from the venue matching; every other paper gets NULL."""
    ranks = load_venue_ranks()
    if ranks is None:
        print("data/processed/venue_ranks.parquet not found: venue ranks skipped")
        return
    cursor.execute("CREATE TEMP TABLE venue_ranks_in (id int, venue_rank text, venue_rank_source text) ON COMMIT DROP")
    copy_rows(cursor, "venue_ranks_in", ["id", "venue_rank", "venue_rank_source"],
              ((int(paper_id), row.venue_rank, row.venue_rank_source) for paper_id, row in ranks.iterrows()))
    cursor.execute("UPDATE papers SET venue_rank = NULL, venue_rank_source = NULL")
    cursor.execute("""
        UPDATE papers SET venue_rank = v.venue_rank, venue_rank_source = v.venue_rank_source
        FROM venue_ranks_in v WHERE papers.id = v.id""")
    print(f"venue ranks: {cursor.rowcount:,} papers ranked")


def seed_authors(cursor: psycopg.Cursor, enriched: pd.DataFrame) -> None:
    """authors (one row per OpenAlex author id) and paper_authors (position = author order, from 0)."""
    authors: dict[str, str] = {}
    links: list[tuple[int, str, int]] = []
    for paper_id, ids, names in zip(enriched["paper_id"], enriched["author_ids"], enriched["author_names"]):
        if ids is None:
            continue
        seen: set[str] = set()
        for position, (author_id, name) in enumerate(zip(ids, names)):
            if not author_id or author_id in seen:      # an author listed twice keeps the first position
                continue
            seen.add(author_id)
            authors.setdefault(author_id, name or author_id)
            links.append((int(paper_id), author_id, position))
    cursor.execute("CREATE TEMP TABLE authors_in (openalex_id text, name text) ON COMMIT DROP")
    copy_rows(cursor, "authors_in", ["openalex_id", "name"], sorted(authors.items()))
    cursor.execute("""INSERT INTO authors (openalex_id, name) SELECT openalex_id, name FROM authors_in
                      ON CONFLICT (openalex_id) DO UPDATE SET name = EXCLUDED.name""")
    cursor.execute("CREATE TEMP TABLE paper_authors_in (paper_id int, openalex_id text, position smallint) ON COMMIT DROP")
    copy_rows(cursor, "paper_authors_in", ["paper_id", "openalex_id", "position"], links)
    cursor.execute("DELETE FROM paper_authors WHERE paper_id IN (SELECT DISTINCT paper_id FROM paper_authors_in)")
    cursor.execute("""INSERT INTO paper_authors (paper_id, author_id, position)
                      SELECT i.paper_id, a.id, i.position FROM paper_authors_in i JOIN authors a USING (openalex_id)""")
    print(f"authors: {len(authors):,} upserted; paper_authors: {len(links):,} (author order kept)")


def seed_citations(cursor: psycopg.Cursor) -> None:
    """Directed OpenAlex citations between dataset papers (the CiteULike-a links stay in the engine files)."""
    directed = load_directed_citations()
    cursor.execute("DELETE FROM citations WHERE source = 'openalex'")
    copy_rows(cursor, "citations", ["citing_id", "cited_id", "source"],
              ((int(a), int(b), "openalex") for a, b in zip(directed["citing_id"], directed["cited_id"])))
    print(f"citations: {len(directed):,} directed OpenAlex links")


def seed_tags(cursor: psycopg.Cursor) -> None:
    """tags.dat -> tags, item-tag.dat -> paper_tags."""
    tags = pd.read_parquet(PROCESSED_DIR / "tags.parquet")
    paper_tags = pd.read_parquet(PROCESSED_DIR / "item_tags.parquet")
    cursor.execute("CREATE TEMP TABLE tags_in (id int, name text) ON COMMIT DROP")
    copy_rows(cursor, "tags_in", ["id", "name"], ((int(t), name) for t, name in zip(tags["tag_id"], tags["tag"])))
    cursor.execute("""INSERT INTO tags (id, name) SELECT id, name FROM tags_in
                      ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name WHERE tags.name <> EXCLUDED.name""")
    cursor.execute("CREATE TEMP TABLE paper_tags_in (paper_id int, tag_id int) ON COMMIT DROP")
    copy_rows(cursor, "paper_tags_in", ["paper_id", "tag_id"],
              ((int(p), int(t)) for p, t in zip(paper_tags["paper_id"], paper_tags["tag_id"])))
    cursor.execute("""INSERT INTO paper_tags (paper_id, tag_id) SELECT paper_id, tag_id FROM paper_tags_in
                      ON CONFLICT DO NOTHING""")
    print(f"tags: {len(tags):,} upserted; paper_tags: {len(paper_tags):,} upserted")


def seed_users(cursor: psycopg.Cursor, demo_password: str, admin_email: str | None, admin_password: str | None) -> None:
    started = time.perf_counter()
    shared_hash = bcrypt.hashpw(demo_password.encode(), bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode()
    cursor.execute("CREATE TEMP TABLE users_in (id int, email text, name text) ON COMMIT DROP")
    copy_rows(cursor, "users_in", ["id", "email", "name"],
              ((u, DEMO_EMAIL.format(user_id=u), f"Demo researcher {u}") for u in range(N_USERS)))
    cursor.execute("""
        INSERT INTO users (id, email, password_hash, role, name, dataset_user_id)
        SELECT id, email, %s, 'researcher', name, id FROM users_in
        ON CONFLICT (id) DO UPDATE SET email = EXCLUDED.email, password_hash = EXCLUDED.password_hash,
            dataset_user_id = EXCLUDED.dataset_user_id""", (shared_hash,))
    print(f"users: {N_USERS:,} demo accounts upserted with one shared bcrypt hash "
          f"({time.perf_counter() - started:.1f} s)")
    if admin_email and admin_password:
        admin_hash = bcrypt.hashpw(admin_password.encode(), bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode()
        cursor.execute("""
            INSERT INTO users (email, password_hash, role, name) VALUES (%s, %s, 'admin', 'Administrator')
            ON CONFLICT (email) DO UPDATE SET password_hash = EXCLUDED.password_hash, role = 'admin'""",
                       (admin_email.lower(), admin_hash))
        print(f"users: admin account {admin_email} upserted")


def seed_interactions(cursor: psycopg.Cursor) -> None:
    cursor.execute("CREATE TEMP TABLE interactions_in (user_id int, paper_id int, split text) ON COMMIT DROP")
    counts = {}
    for split in SPLIT_NAMES:
        frame = load_split(split)
        counts[split] = len(frame)
        copy_rows(cursor, "interactions_in", ["user_id", "paper_id", "split"],
                  ((int(u), int(p), split) for u, p in zip(frame["user_id"], frame["paper_id"])))
    cursor.execute("""
        INSERT INTO interactions_original (user_id, paper_id, split)
        SELECT user_id, paper_id, split FROM interactions_in
        ON CONFLICT (user_id, paper_id) DO UPDATE SET split = EXCLUDED.split""")
    print(f"interactions_original: {sum(counts.values()):,} upserted " + str(counts))


def main() -> None:
    """Seed everything in one transaction (all or nothing)."""
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL"))
    args = parser.parse_args()
    demo_password = os.environ.get("DEMO_PASSWORD")
    if not args.database_url or not demo_password:
        sys.exit("DATABASE_URL and DEMO_PASSWORD must be set in .env")

    started = time.perf_counter()
    enriched = pd.read_parquet(OPENALEX_PATH) if OPENALEX_PATH.exists() else None
    if enriched is None:
        print("data/enriched/openalex.parquet not found: OpenAlex metadata, authors and citations skipped")
    with psycopg.connect(psycopg_url(args.database_url)) as connection, connection.cursor() as cursor:
        topic_node, topics, fine_nodes = seed_taxonomy(cursor, enriched)
        seed_papers(cursor, topic_node, topics, enriched, fine_nodes)
        seed_venue_ranks(cursor)
        if enriched is not None:
            seed_authors(cursor, enriched)
            seed_citations(cursor)
        seed_tags(cursor)
        seed_users(cursor, demo_password, os.environ.get("ADMIN_EMAIL"), os.environ.get("ADMIN_PASSWORD"))
        seed_interactions(cursor)
        cursor.execute("SELECT count(*) FROM users")
        n_users = cursor.fetchone()[0]
    print(f"done in {time.perf_counter() - started:.1f} s ({n_users:,} users in the database)")


if __name__ == "__main__":
    main()
