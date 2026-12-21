"""Load CiteULike-a into PostgreSQL: taxonomy, papers, the 5,551 demo users, interactions_original.

Idempotent: every step is an upsert (INSERT ... ON CONFLICT), so rerunning updates rows in place
and never duplicates them; portal data (saves, votes, tags, sign-ups) is never touched.
Fast: rows are streamed with COPY into temporary tables, then upserted in one statement each.

- taxonomy_nodes : the current topic source (k-means: 12 fields -> 60 subfields).
- papers         : id = engine paper_id, title, abstract, citeulike_id, taxonomy topic.
- users          : one demo account per dataset user, id = dataset user index,
                   email demo{user_id}@researchhub.local. They all share ONE bcrypt hash of
                   DEMO_PASSWORD (.env), computed once, so seeding takes seconds instead of
                   5,551 x 0.2 s of hashing. Plus one admin account (ADMIN_EMAIL / ADMIN_PASSWORD).
- tags, paper_tags : the CiteULike-a tags (tags.dat, item-tag.dat), for display and search only.
- interactions_original : every (user, paper) with its frozen split label.

Run from the repository root, after `alembic upgrade head`:
    python pipeline/seed_db.py                      # DATABASE_URL from .env
    python pipeline/seed_db.py --database-url ...   # another database (the tests use this)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import bcrypt
import pandas as pd
import psycopg
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine.data import N_USERS, PROCESSED_DIR, REPO_ROOT, load_papers, load_split  # noqa: E402
from engine.topics import NO_TOPIC, load_topic_assignment  # noqa: E402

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


def seed_taxonomy(cursor: psycopg.Cursor):
    """Upsert fields and subfields of the current topic source; return ({topic_id: node id}, topics)."""
    topics = load_topic_assignment()
    field_node = {}
    for parent_id in sorted(set(topics.topic_parent.values())):
        name = topics.parent_names.get(parent_id, f"field {parent_id}")
        cursor.execute(
            """INSERT INTO taxonomy_nodes (name, level, parent_id, source, external_id)
               VALUES (%s, 'field', NULL, %s, %s)
               ON CONFLICT (source, level, external_id) DO UPDATE SET name = EXCLUDED.name
               RETURNING id""", (name, topics.source, parent_id))
        field_node[parent_id] = cursor.fetchone()[0]
    topic_node = {}
    for topic_id, parent_id in sorted(topics.topic_parent.items()):
        cursor.execute(
            """INSERT INTO taxonomy_nodes (name, level, parent_id, source, external_id)
               VALUES (%s, 'subfield', %s, %s, %s)
               ON CONFLICT (source, level, external_id) DO UPDATE SET name = EXCLUDED.name, parent_id = EXCLUDED.parent_id
               RETURNING id""", (topics.topic_name(topic_id), field_node[parent_id], topics.source, topic_id))
        topic_node[topic_id] = cursor.fetchone()[0]
    print(f"taxonomy_nodes: {len(field_node)} fields, {len(topic_node)} subfields (source: {topics.source})")
    return topic_node, topics


def seed_papers(cursor: psycopg.Cursor, topic_node: dict[int, int], topics) -> None:
    papers = load_papers()
    cursor.execute("CREATE TEMP TABLE papers_in (id int, citeulike_id int, title text, abstract text, topic int) ON COMMIT DROP")
    rows = ((int(p.paper_id), int(p.citeulike_id), p.title, p.abstract or None,
             topic_node.get(int(topics.paper_topic[p.paper_id])) if topics.paper_topic[p.paper_id] != NO_TOPIC else None)
            for p in papers.itertuples(index=False))
    copy_rows(cursor, "papers_in", ["id", "citeulike_id", "title", "abstract", "topic"], rows)
    cursor.execute("""
        INSERT INTO papers (id, citeulike_id, title, abstract, taxonomy_topic_id)
        SELECT id, citeulike_id, title, abstract, topic FROM papers_in
        ON CONFLICT (id) DO UPDATE SET citeulike_id = EXCLUDED.citeulike_id, title = EXCLUDED.title,
            abstract = EXCLUDED.abstract, taxonomy_topic_id = EXCLUDED.taxonomy_topic_id""")
    print(f"papers: {len(papers):,} upserted (metadata columns left for OpenAlex)")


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
    with psycopg.connect(psycopg_url(args.database_url)) as connection, connection.cursor() as cursor:
        topic_node, topics = seed_taxonomy(cursor)
        seed_papers(cursor, topic_node, topics)
        seed_tags(cursor)
        seed_users(cursor, demo_password, os.environ.get("ADMIN_EMAIL"), os.environ.get("ADMIN_PASSWORD"))
        seed_interactions(cursor)
        cursor.execute("SELECT count(*) FROM users")
        n_users = cursor.fetchone()[0]
    print(f"done in {time.perf_counter() - started:.1f} s ({n_users:,} users in the database)")


if __name__ == "__main__":
    main()
