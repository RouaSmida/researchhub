"""Encode all 16,980 papers with SPECTER2 and build the FAISS index.

Output: artifacts/specter2_embeddings.npy  float32 (16980, 768), row i = paper_id i, L2-normalised
        artifacts/specter2.faiss           exact inner-product index over the same vectors
        artifacts/specter2_text_sha1.npy   sha1 of each paper's (title, abstract) that was encoded
        artifacts/specter2_chunks/         checkpoint during a full run (deleted once assembled)

Papers are processed sorted by text length, so each batch has similar lengths and padding is small.
Each finished chunk is saved at once; a rerun skips chunks that already exist.
Embeddings are item features (text only, no interactions), so encoding every paper, including
the cold-start ones, leaks nothing.

Run from the repository root:
    python pipeline/build_embeddings.py --benchmark 200   # time 200 papers, project the full run
    python pipeline/build_embeddings.py                    # full run (resumes)
    python pipeline/build_embeddings.py --changed-only     # re-encode only papers whose text changed

--changed-only compares the sha1 of every paper's current title + abstract with the sha1 stored at
encoding time, re-encodes only the papers that differ, updates their rows in place and rebuilds
the FAISS index. (The very first time, before hashes existed, pass --previous-papers with the
papers.parquet that was encoded, so the stored hashes can be rebuilt from it.)
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine.content_semantic import (  # noqa: E402
    EMBEDDINGS_PATH, FAISS_INDEX_PATH, build_faiss_index, encode, load_specter2, specter2_inputs,
)
from engine.data import ARTIFACTS_DIR, N_PAPERS, load_papers  # noqa: E402

CHUNK_DIR = ARTIFACTS_DIR / "specter2_chunks"
TEXT_HASHES_PATH = ARTIFACTS_DIR / "specter2_text_sha1.npy"
CHUNK_SIZE = 512
BATCH_SIZE = 16
SEED = 42


def text_hashes(papers) -> np.ndarray:
    """sha1 of title + abstract for every paper (row = paper_id), as 40-byte hex strings."""
    texts = (papers["title"].fillna("") + "\x1f" + papers["abstract"].fillna("")).tolist()
    return np.array([hashlib.sha1(text.encode("utf-8")).hexdigest() for text in texts], dtype="S40")


def save_index(embeddings: np.ndarray) -> None:
    import faiss

    faiss.write_index(build_faiss_index(embeddings), str(FAISS_INDEX_PATH))


def benchmark(n_papers: int) -> None:
    """Encode a random sample of papers and project the time for the whole catalogue."""
    import torch

    papers = load_papers()
    tokenizer, model = load_specter2()
    sample = papers.sample(n=n_papers, random_state=SEED)
    texts = specter2_inputs(sample["title"].tolist(), sample["abstract"].tolist(), tokenizer.sep_token)
    texts = sorted(texts, key=len)  # same length-sorting as the full run
    encode(texts[:BATCH_SIZE], tokenizer, model, BATCH_SIZE)  # warm-up (first call is slower)

    started = time.perf_counter()
    vectors = encode(texts, tokenizer, model, BATCH_SIZE)
    seconds = time.perf_counter() - started
    per_paper = seconds / n_papers
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads, batch size {BATCH_SIZE}")
    print(f"Encoded {n_papers} papers in {seconds:.1f}s = {per_paper * 1000:.0f} ms/paper "
          f"({1 / per_paper:.1f} papers/s); vectors {vectors.shape}, norm {np.linalg.norm(vectors[0]):.3f}")
    print(f"Projected time for {N_PAPERS:,} papers: {per_paper * N_PAPERS / 60:.1f} minutes")


def encode_all() -> None:
    """Encode every paper in length-sorted chunks with a resumable checkpoint, then assemble."""
    papers = load_papers()
    tokenizer, model = load_specter2()
    texts = specter2_inputs(papers["title"].tolist(), papers["abstract"].tolist(), tokenizer.sep_token)
    order = np.argsort([len(text) for text in texts], kind="stable")
    chunks = [order[start:start + CHUNK_SIZE] for start in range(0, N_PAPERS, CHUNK_SIZE)]

    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for chunk_number, paper_ids in enumerate(chunks):
        chunk_path = CHUNK_DIR / f"chunk_{chunk_number:03d}.npz"
        if chunk_path.exists():
            continue
        vectors = encode([texts[i] for i in paper_ids], tokenizer, model, BATCH_SIZE)
        np.savez(chunk_path, paper_ids=paper_ids, vectors=vectors)
        minutes = (time.perf_counter() - started) / 60
        print(f"  chunk {chunk_number + 1}/{len(chunks)} saved ({minutes:.1f} min elapsed)", flush=True)

    embeddings = np.zeros((N_PAPERS, 768), dtype=np.float32)
    filled = np.zeros(N_PAPERS, dtype=bool)
    for chunk_path in sorted(CHUNK_DIR.glob("chunk_*.npz")):
        chunk = np.load(chunk_path)
        embeddings[chunk["paper_ids"]] = chunk["vectors"]
        filled[chunk["paper_ids"]] = True
    assert filled.all(), f"{(~filled).sum()} papers missing from the chunks"

    np.save(EMBEDDINGS_PATH, embeddings)
    np.save(TEXT_HASHES_PATH, text_hashes(papers))
    save_index(embeddings)
    shutil.rmtree(CHUNK_DIR)  # the checkpoint is only needed while a full run is in progress
    print(f"Saved {EMBEDDINGS_PATH.relative_to(ARTIFACTS_DIR.parent)} {embeddings.shape} "
          f"and {FAISS_INDEX_PATH.relative_to(ARTIFACTS_DIR.parent)}")


def update_changed(previous_papers: Path | None) -> None:
    """Re-encode only the papers whose title or abstract changed since they were encoded."""
    import pandas as pd

    papers = load_papers()
    embeddings = np.load(EMBEDDINGS_PATH)
    if TEXT_HASHES_PATH.exists():
        stored = np.load(TEXT_HASHES_PATH)
    elif previous_papers is not None:
        stored = text_hashes(pd.read_parquet(previous_papers))
        print(f"No stored hashes yet: rebuilt them from {previous_papers}")
    else:
        sys.exit("no stored text hashes: pass --previous-papers <the papers.parquet that was encoded>")

    current = text_hashes(papers)
    changed = np.flatnonzero(stored != current)
    print(f"{len(changed):,} of {N_PAPERS:,} papers changed text since encoding")
    if len(changed):
        tokenizer, model = load_specter2()
        texts = specter2_inputs(papers["title"].tolist(), papers["abstract"].tolist(), tokenizer.sep_token)
        changed = changed[np.argsort([len(texts[i]) for i in changed], kind="stable")]
        started = time.perf_counter()
        new_vectors = encode([texts[i] for i in changed], tokenizer, model, BATCH_SIZE)
        cosine_old_new = (embeddings[changed] * new_vectors).sum(axis=1)
        embeddings[changed] = new_vectors
        print(f"Re-encoded {len(changed):,} papers in {time.perf_counter() - started:.0f}s; "
              f"cosine(old, new) min {cosine_old_new.min():.3f}, median {np.median(cosine_old_new):.3f}")
        np.save(EMBEDDINGS_PATH, embeddings)
        save_index(embeddings)
        print(f"Updated rows in place in {EMBEDDINGS_PATH.name} and rebuilt {FAISS_INDEX_PATH.name}")
    np.save(TEXT_HASHES_PATH, current)
    if CHUNK_DIR.exists():
        shutil.rmtree(CHUNK_DIR)  # its vectors predate the text change: a resume must not reuse them


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode papers with SPECTER2.")
    parser.add_argument("--benchmark", type=int, default=None, help="only time N random papers")
    parser.add_argument("--changed-only", action="store_true", help="re-encode only papers whose text changed")
    parser.add_argument("--previous-papers", type=Path, default=None,
                        help="papers.parquet that was encoded (only needed once, before hashes exist)")
    args = parser.parse_args()
    if args.benchmark:
        benchmark(args.benchmark)
    elif args.changed_only:
        update_changed(args.previous_papers)
    else:
        encode_all()


if __name__ == "__main__":
    main()
