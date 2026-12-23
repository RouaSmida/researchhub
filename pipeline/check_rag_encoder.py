"""Check that SPECTER2 query vectors are compatible with the stored paper vectors.

The paper vectors in artifacts/specter2_embeddings.npy were built with the PROXIMITY adapter
(title [SEP] abstract). For the assistant, a question is short free text, so SPECTER2's
model card recommends the ADHOC_QUERY adapter for the query and the proximity adapter for the
candidates. This script measures that claim on our corpus instead of trusting it:

    queries  = 300 random papers, each represented by a short query
               (a) its title only, (b) one sentence from the middle of its abstract
    target   = the paper itself among all 16,980 papers
    compare  = query adapter (adhoc_query vs proximity) x paper vectors (raw vs mean-centred)
    metrics  = Recall@8 and MRR of the target paper

It also records the encoder's memory cost (RSS delta) and first-call latency, the numbers the
chat service pays when it loads the encoder lazily.

Run:  python -m pipeline.check_rag_encoder      -> reports/assistant_encoder_check.json
"""

from __future__ import annotations

import json
import re
import time

import numpy as np
import psutil

from engine.content_semantic import BASE_MODEL, PROXIMITY_ADAPTER, center_embeddings, load_embeddings
from engine.data import REPORTS_DIR, load_papers
from engine.rag import ADHOC_QUERY_ADAPTER, clean_text

N_QUERIES = 300
SEED = 7
OUTPUT_PATH = REPORTS_DIR / "assistant_encoder_check.json"


def middle_sentence(abstract: str) -> str:
    """A sentence from the middle of the abstract: a 'key fact' query that is not the title."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", clean_text(abstract)) if len(s.split()) >= 6]
    if not sentences:
        return ""
    return sentences[len(sentences) // 2]


def encode_queries(texts: list[str], tokenizer, model) -> np.ndarray:
    """Encode raw query text (no [SEP]) into L2-normalised [CLS] vectors."""
    import torch

    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            inputs = tokenizer(texts[start:start + 32], padding=True, truncation=True, max_length=64,
                               return_tensors="pt", return_token_type_ids=False)
            cls = model(**inputs).last_hidden_state[:, 0, :]
            vectors.append(torch.nn.functional.normalize(cls, dim=1).numpy())
    return np.vstack(vectors).astype(np.float32)


def rank_metrics(query_vectors: np.ndarray, paper_vectors: np.ndarray, targets: np.ndarray) -> dict:
    """Recall@8 and MRR of each query's own paper."""
    scores = query_vectors @ paper_vectors.T
    target_scores = scores[np.arange(len(targets)), targets]
    ranks = 1 + (scores > target_scores[:, None]).sum(axis=1)
    return {"recall_at_8": round(float((ranks <= 8).mean()), 3),
            "mrr": round(float((1.0 / ranks).mean()), 3),
            "median_rank": int(np.median(ranks))}


def main() -> None:
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer

    papers = load_papers()
    raw = load_embeddings()
    centred = center_embeddings(raw)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(papers), size=N_QUERIES, replace=False)
    titles = [clean_text(t) for t in papers["title"].to_numpy()[sample]]
    sentences = [middle_sentence(a) for a in papers["abstract"].to_numpy()[sample]]

    process = psutil.Process()
    rss_before = process.memory_info().rss
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoAdapterModel.from_pretrained(BASE_MODEL)
    model.load_adapter(ADHOC_QUERY_ADAPTER, source="hf", load_as="adhoc_query")
    model.load_adapter(PROXIMITY_ADAPTER, source="hf", load_as="proximity")
    model.eval()
    model.set_active_adapters("adhoc_query")
    encode_queries(["warm-up query"], tokenizer, model)
    first_call_seconds = time.perf_counter() - start
    rss_after = process.memory_info().rss
    start = time.perf_counter()
    for _ in range(20):
        encode_queries(["protein folding simulations with molecular dynamics"], tokenizer, model)
    warm_ms = (time.perf_counter() - start) / 20 * 1000

    results = {}
    for query_kind, texts in (("title", titles), ("abstract_sentence", sentences)):
        keep = np.array([bool(t) for t in texts])
        targets = sample[keep]
        kept_texts = [t for t in texts if t]
        for adapter in ("adhoc_query", "proximity"):
            model.set_active_adapters(adapter)
            vectors = encode_queries(kept_texts, tokenizer, model)
            for paper_kind, paper_vectors in (("raw", raw), ("centred", centred)):
                key = f"{query_kind}|{adapter}|{paper_kind}"
                results[key] = rank_metrics(vectors, paper_vectors, targets) | {"n": int(keep.sum())}
                print(f"{key:40s} {results[key]}")

    report = {
        "n_queries": N_QUERIES,
        "paper_vectors": "artifacts/specter2_embeddings.npy (proximity adapter, title [SEP] abstract)",
        "results": results,
        "encoder_memory_mb": round((rss_after - rss_before) / 2**20),
        "encoder_first_call_seconds": round(first_call_seconds, 2),
        "encoder_warm_query_ms": round(warm_ms, 1),
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
