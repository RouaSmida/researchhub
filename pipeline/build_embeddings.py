"""Encode all 16,980 papers with SPECTER2 and build the FAISS index.

Output: artifacts/specter2_embeddings.npy  float32 (16980, 768), row i = paper_id i, L2-normalised
        artifacts/specter2.faiss           exact inner-product index over the same vectors
        artifacts/specter2_chunks/         checkpoint: one .npz per chunk of papers (resumable)

Papers are processed sorted by text length, so each batch has similar lengths and padding is small.
Each finished chunk is saved at once; a rerun skips chunks that already exist.
Embeddings are item features (text only, no interactions), so encoding every paper, including
the cold-start ones, leaks nothing.

Run from the repository root:
    python pipeline/build_embeddings.py --benchmark 200   # time 200 papers, project the full run
    python pipeline/build_embeddings.py                    # full run (resumes)
"""

from __future__ import annotations

import argparse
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
CHUNK_SIZE = 512
BATCH_SIZE = 16
SEED = 42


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
    import faiss

    faiss.write_index(build_faiss_index(embeddings), str(FAISS_INDEX_PATH))
    print(f"Saved {EMBEDDINGS_PATH.relative_to(ARTIFACTS_DIR.parent)} {embeddings.shape} "
          f"and {FAISS_INDEX_PATH.relative_to(ARTIFACTS_DIR.parent)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode papers with SPECTER2.")
    parser.add_argument("--benchmark", type=int, default=None, help="only time N random papers")
    args = parser.parse_args()
    if args.benchmark:
        benchmark(args.benchmark)
    else:
        encode_all()


if __name__ == "__main__":
    main()
