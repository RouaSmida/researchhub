"""Token attribution for the semantic match: which words of a recommended paper drove its
SPECTER2 similarity to the user's closest library paper.

What is explained
    The similar_paper rule shows "Very close to <library paper> (similarity 0.80)". That number is
    the cosine of the two papers' mean-centred SPECTER2 vectors (engine/content_semantic.py):
        target(x) = normalise(normalise(CLS(x)) - corpus_mean) . library_vector_centred
    where x is the recommended paper's "title [SEP] abstract", encoded exactly as the stored vectors
    (allenai/specter2_base + the proximity adapter, 512 tokens, [CLS] of the last layer).

Method: Integrated Gradients (Captum, LayerIntegratedGradients on the input word embeddings)
    The attributions of the input tokens add up (approximately, see `delta`) to
    target(x) - target(baseline). The baseline keeps [CLS] and the [SEP] tokens and replaces every
    other token by [PAD]: "the same paper with its words blanked out".
    Sub-word tokens are summed into words (the tokenizer's word_ids), so "##ization" counts for
    its whole word. Punctuation and English stop words are left out of the ranking.

Cost: torch and the model load on the first call only (lazy, thread-safe), never on the
recommendation path. One pair takes a few seconds on CPU; the API caches results per pair.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

logger = logging.getLogger(__name__)

IG_STEPS = 32               # Riemann steps of the path integral (delta is reported to check it)
IG_INTERNAL_BATCH = 8       # steps evaluated per forward/backward pass (bounds memory)
TOP_WORDS = 10
WORD = re.compile(r"\w", re.UNICODE)


@dataclass
class WordScore:
    """One word occurrence of the recommended paper with its attribution."""

    text: str
    segment: str            # "title" or "abstract"
    start: int              # character offsets inside that segment
    end: int
    score: float


@dataclass
class Attribution:
    """Result for one (recommended paper, library paper) pair."""

    paper_id: int
    library_paper_id: int
    similarity: float           # target(x): the centred cosine the similar_paper rule shows
    baseline_similarity: float  # target(baseline)
    delta: float                # IG completeness error: sum(attributions) - (similarity - baseline)
    words: list[WordScore] = field(default_factory=list)   # every content word, in reading order
    truncated: bool = False     # text longer than 512 tokens: the tail had no influence
    seconds: float = 0.0

    def top(self, n: int = TOP_WORDS) -> list[WordScore]:
        """The n words with the largest positive attribution."""
        positive = [word for word in self.words if word.score > 0]
        return sorted(positive, key=lambda word: word.score, reverse=True)[:n]

    def to_dict(self) -> dict:
        return asdict(self)


def is_content_word(text: str) -> bool:
    """Words that can be ranked: contain a letter or digit and are not English stop words."""
    return bool(WORD.search(text)) and text.lower() not in ENGLISH_STOP_WORDS


def remove_words(title: str, abstract: str, words: list[WordScore]) -> tuple[str, str]:
    """The paper's title and abstract with the given word occurrences deleted (for the deletion test)."""
    texts = {"title": title, "abstract": abstract}
    for segment in ("title", "abstract"):
        spans = sorted(((w.start, w.end) for w in words if w.segment == segment), reverse=True)
        text = texts[segment]
        for start, end in spans:
            text = text[:start] + text[end:]
        texts[segment] = re.sub(r"\s{2,}", " ", text).strip()
    return texts["title"], texts["abstract"]


class SimilarityAttributor:
    """Integrated Gradients over SPECTER2 (proximity adapter), loaded on first use."""

    def __init__(self, embeddings: np.ndarray, steps: int = IG_STEPS, internal_batch_size: int = IG_INTERNAL_BATCH,
                 threads: int = 4):
        """embeddings: the raw stored SPECTER2 vectors (artifacts/specter2_embeddings.npy).

        threads: torch CPU threads (4 in an API worker, so other requests keep cores).
        """
        self.threads = threads
        self.mean = embeddings.mean(axis=0).astype(np.float32)
        self.steps = steps
        self.internal_batch_size = internal_batch_size
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None
        self.memory_mb: float | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self) -> None:
        import psutil
        import torch

        from engine.content_semantic import load_specter2

        torch.set_num_threads(max(1, min(self.threads, torch.get_num_threads())))
        rss_before = psutil.Process().memory_info().rss
        started = time.perf_counter()
        self._tokenizer, self._model = load_specter2()
        self.load_seconds = time.perf_counter() - started
        self.memory_mb = (psutil.Process().memory_info().rss - rss_before) / 2**20
        logger.info("attribution model loaded in %.1f s, +%.0f MB RSS", self.load_seconds, self.memory_mb)

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._model is None:
                self._load()

    # ------------------------------------------------------------------ helpers
    def centred_target(self, library_vector_raw: np.ndarray):
        """The library paper's centred vector as a torch tensor."""
        import torch

        centred = library_vector_raw - self.mean
        return torch.from_numpy((centred / np.linalg.norm(centred)).astype(np.float32))

    def _similarity_fn(self, target, attention_mask):
        """forward(input_ids) -> centred cosine with the library paper, one value per batch row."""
        import torch

        mean = torch.from_numpy(self.mean)

        def forward(input_ids):
            mask = attention_mask.expand(input_ids.shape[0], -1)
            cls = self._model(input_ids=input_ids, attention_mask=mask).last_hidden_state[:, 0, :]
            vector = torch.nn.functional.normalize(cls, dim=1)
            centred = torch.nn.functional.normalize(vector - mean, dim=1)
            return centred @ target

        return forward

    def _encode(self, title: str, abstract: str):
        from engine.content_semantic import MAX_LENGTH, specter2_inputs

        text = specter2_inputs([title], [abstract], self._tokenizer.sep_token)[0]
        inputs = self._tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
                                 return_offsets_mapping=True, return_token_type_ids=False)
        return text, inputs

    def similarity(self, title: str, abstract: str, library_vector_raw: np.ndarray) -> float:
        """Centred cosine of the (re-)encoded paper with the library paper; no gradients."""
        import torch

        self.ensure_loaded()
        target = self.centred_target(library_vector_raw)
        with self._lock, torch.inference_mode():
            _, inputs = self._encode(title, abstract)
            forward = self._similarity_fn(target, inputs["attention_mask"])
            return float(forward(inputs["input_ids"])[0])

    # ------------------------------------------------------------------ main entry
    def attribute(self, paper_id: int, title: str, abstract: str, library_paper_id: int,
                  library_vector_raw: np.ndarray) -> Attribution:
        """Integrated Gradients of the centred similarity w.r.t. the input word embeddings."""
        import torch
        from captum.attr import LayerIntegratedGradients

        self.ensure_loaded()
        started = time.perf_counter()
        target = self.centred_target(library_vector_raw)
        with self._lock:
            text, inputs = self._encode(title, abstract)
            input_ids = inputs["input_ids"]
            special = set(self._tokenizer.all_special_ids)
            baseline = torch.tensor([[t if t in special else self._tokenizer.pad_token_id
                                      for t in input_ids[0].tolist()]])
            forward = self._similarity_fn(target, inputs["attention_mask"])
            ig = LayerIntegratedGradients(forward, self._model.get_input_embeddings())
            attributions, delta = ig.attribute(input_ids, baselines=baseline, n_steps=self.steps,
                                               internal_batch_size=self.internal_batch_size,
                                               return_convergence_delta=True)
            with torch.inference_mode():
                similarity = float(forward(input_ids)[0])
                baseline_similarity = float(forward(baseline)[0])
        token_scores = attributions.sum(dim=-1)[0].detach().numpy()
        words = self._words(text, title, inputs, token_scores)
        truncated = int(inputs["offset_mapping"][0][-2][1]) < len(text)
        return Attribution(paper_id, library_paper_id, round(similarity, 4), round(baseline_similarity, 4),
                           round(float(delta[0]), 4), words, truncated, round(time.perf_counter() - started, 2))

    def _words(self, text: str, title: str, inputs, token_scores: np.ndarray) -> list[WordScore]:
        """Sum sub-word token scores into words; map offsets to the title or the abstract."""
        abstract_start = len(title) + len(self._tokenizer.sep_token)
        offsets = inputs["offset_mapping"][0].tolist()
        word_ids = inputs.word_ids(0)
        grouped: dict[int, list[int]] = {}
        for position, word_id in enumerate(word_ids):
            if word_id is not None and offsets[position][1] > offsets[position][0]:
                grouped.setdefault(word_id, []).append(position)
        words = []
        for positions in grouped.values():
            start, end = offsets[positions[0]][0], offsets[positions[-1]][1]
            word = text[start:end]
            if not is_content_word(word) or word == self._tokenizer.sep_token:
                continue
            score = float(sum(token_scores[p] for p in positions))
            if end <= len(title):
                words.append(WordScore(word, "title", start, end, round(score, 5)))
            elif start >= abstract_start:
                words.append(WordScore(word, "abstract", start - abstract_start, end - abstract_start, round(score, 5)))
        return words
