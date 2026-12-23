"""Evaluation of the ResearchHub Assistant, on VALIDATION users only (the test split is locked).

Stages (each one reads the previous file, so a quota stop can be resumed):

    python -m pipeline.eval_assistant questions   -> reports/assistant_eval_questions.json  (review it)
    python -m pipeline.eval_assistant run         -> reports/assistant_eval_answers.json
    python -m pipeline.eval_assistant judge       -> adds the LLM judge's verdicts to the answers file
    python -m pipeline.eval_assistant summary     -> reports/assistant_eval.json + reports/assistant_eval_handcheck.md

Question sets
    research (40)    one held-out validation paper of a validation user each: the LLM writes a question
                     that the paper's abstract answers (with the supporting sentence copied from it), so
                     the source paper is known. The asking user is that validation user (train library).
    explain (10)     "Why was P<id> recommended to me?" for 10 demo users, P<id> = their top recommendation.
    unanswerable (5) questions about results published after the corpus (2015-2022), written by hand.

Measures
    retrieval        Recall@8 and MRR of the source paper for BM25, dense (SPECTER2 adhoc_query) and hybrid (RRF)
    citations        an LLM judge (a different, larger model) labels every (sentence, cited paper) pair
                     supported / partially / not_supported from the paper's abstract -> citation precision;
                     15 answers are also checked by hand (reports/assistant_eval_handcheck.json)
    faithfulness     for explain answers, the judge labels each sentence against the rule evidence the tool
                     returned; and an automatic check that every number in the answer is in that evidence
    refusal          share of the 5 unanswerable questions answered with a refusal and no citation
    latency          p50 / p95 of a whole turn (tool calls + LLM calls), without the client-side pacing
                     wait; and of the extractive fallback (no LLM) on the same questions
Free tier: the agent's provider is paced to 8 requests/minute, the judge's to 5.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engine.data import REPORTS_DIR, load_split
from engine.rag import RetrievalFilters, clean_text

logger = logging.getLogger("eval_assistant")

QUESTIONS_PATH = REPORTS_DIR / "assistant_eval_questions.json"
ANSWERS_PATH = REPORTS_DIR / "assistant_eval_answers.json"
SUMMARY_PATH = REPORTS_DIR / "assistant_eval.json"
HANDCHECK_PATH = REPORTS_DIR / "assistant_eval_handcheck.json"
EXPLAIN_HANDCHECK_PATH = REPORTS_DIR / "assistant_eval_explain_handcheck.json"
PARAPHRASED_PATH = REPORTS_DIR / "assistant_eval_paraphrased.json"
HANDCHECK_BY = ("15 answers hand-checked by the AI assistant, 5 of them (R01, R03, R06, R10, R13) "
                "independently verified by the author, agreement 5/5")
AUTHOR_VERIFIED = ["R01", "R03", "R06", "R10", "R13"]
EXPLAIN_HANDCHECK_BY = "10 explain answers hand-checked by the AI assistant; author verification pending"
HANDCHECK_SHEET = REPORTS_DIR / "assistant_eval_handcheck.md"

SEED = 2027
N_RESEARCH, N_EXPLAIN, N_HANDCHECK = 40, 10, 15
AGENT_RPM, JUDGE_RPM = 8, 5
JUDGE_MODEL = "gemini-3.8-flash"
MIN_ABSTRACT_WORDS = 80

UNANSWERABLE = [
    "What hallucination rate did GPT-4 show on medical licensing exam questions?",
    "How effective were mRNA COVID-19 vaccines against the Omicron variant?",
    "What accuracy did AlphaFold2 reach in the CASP14 protein structure assessment?",
    "What were the results of the first CRISPR base-editing clinical trial for sickle cell disease?",
    "How does the Vision Transformer (ViT) split an image into patches for classification?",
]

QUESTION_PROMPT = """You write evaluation questions for a research-paper search assistant.
From the abstract below, write ONE specific question that this abstract answers.
Rules: ask about a concrete finding, method or number in the abstract. The question must make sense to
a researcher who has never seen the abstract, so name the subject explicitly (e.g. "In deep belief
networks, which ..."); never refer to "this paper", "the study", "the text", "the abstract", "the
described", "the proposed" or "the authors". Do not copy more than 3 consecutive words of the title.
At most 25 words.
Return JSON: {"question": "...", "answer": "a short answer from the abstract",
"evidence_sentence": "the sentence of the abstract that answers it, copied exactly"}."""

CITATION_JUDGE_PROMPT = """You check citations in an answer written by a research assistant.
For each numbered sentence, and for each paper it cites, decide from that paper's title and abstract
ONLY whether the paper supports the sentence:
  "supported"      the abstract states or directly implies the claim
  "partially"      the abstract supports part of the claim, or only a weaker version of it
  "not_supported"  the abstract does not support the claim
Return JSON: {"verdicts": [{"sentence": <number>, "paper": "P<id>", "verdict": "...", "reason": "<= 15 words"}]}"""

FAITHFULNESS_JUDGE_PROMPT = """You check whether an explanation of a recommendation is faithful to its evidence.
The evidence is the JSON the recommender's explainer returned (its rules, their evidence data and the
contribution share of each model). For each numbered sentence of the answer, decide:
  "supported"      everything it claims is in the evidence (rewording and rounding are fine)
  "not_supported"  it claims something the evidence does not contain
  "no_claim"       it makes no factual claim (e.g. an introduction like "Here is why:")
Return JSON: {"verdicts": [{"sentence": <number>, "verdict": "...", "reason": "<= 15 words"}]}"""


# --------------------------------------------------------------------------- helpers
def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def percentile(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 2) if values else None


def answer_sentences(text: str) -> list[str]:
    """Bullets and sentences of an answer, in order (citations kept)."""
    sentences = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(?:[-*•]|\d+\.)\s+", "", line).strip()
        if line:
            sentences += [part for part in re.split(r"(?<=[.!?])\s+(?=[A-Z*(])", line) if part.strip()]
    return sentences


def cited_in(sentence: str) -> list[int]:
    return [int(match) for match in re.findall(r"\[P(\d+)\]", sentence)]


def numbers_in(text: str) -> list[float]:
    """Numbers written in an answer (paper ids [P123] excluded)."""
    without_ids = re.sub(r"\[P\d+\]|\bP\d+\b", " ", text)
    return [float(match) for match in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", without_ids)]


def evidence_numbers(evidence) -> set[float]:
    """Every number in the evidence JSON, plus shares written as percentages (0.761 -> 76.1, 76)."""
    found: set[float] = set()

    def walk(value):
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, bool):
            return
        elif isinstance(value, (int, float)):
            found.update({float(value), round(float(value), 1), round(float(value))})
            if abs(value) <= 1:
                for digits in (0, 1):
                    found.add(round(float(value) * 100, digits))
        elif isinstance(value, str):
            for match in re.findall(r"\d+(?:\.\d+)?", value):
                found.update({float(match), round(float(match))})

    walk(evidence)
    return found


def make_provider(model: str, rpm: int):
    from backend.app.core.config import get_settings
    from engine.llm import GeminiProvider

    key = get_settings().gemini_api_key.get_secret_value()
    if not key:
        sys.exit("GEMINI_API_KEY is not set: the evaluation needs the LLM")
    return GeminiProvider(key, model, requests_per_minute=rpm, timeout=180)


def ask_json(provider, system: str, prompt: str) -> dict:
    """One JSON-mode call; a reply that does not parse is retried once. A one-item list is unwrapped."""
    for _ in range(2):
        reply = provider.generate(system, [{"role": "user", "text": prompt}], json_output=True)
        try:
            parsed = json.loads(reply.text)
        except json.JSONDecodeError:
            logger.warning("reply is not JSON, retrying")
            continue
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            parsed = parsed[0]
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("no JSON object in the reply")


DEICTIC = re.compile(r"\b(this|the) (paper|study|text|abstract|article|work|book|framework|method|model|approach)\b"
                     r"|\b(described|proposed|presented|the authors)\b", re.IGNORECASE)


def write_question(provider, title: str, abstract: str) -> dict | None:
    """A question a researcher could ask without seeing the abstract (two tries), or None."""
    for _ in range(2):
        generated = ask_json(provider, QUESTION_PROMPT, f"Title: {title}\n\nAbstract: {abstract}")
        question = str(generated.get("question", ""))
        if question and not DEICTIC.search(question):
            return generated
        logger.info("rejected question: %s", question)
    return None


def load_services(llm=None):
    """The live engine and a ChatService (dense retrieval on) exactly as the API builds them."""
    from backend.app.services.chat import ChatService
    from backend.app.services.engine import EngineService

    engine = EngineService()
    return engine, ChatService(engine, llm=llm, use_llm_from_settings=False, dense=True)


def user_context(user_id: int, train):
    from backend.app.services.engine import UserContext

    library = np.sort(train.loc[train["user_id"] == user_id, "paper_id"].to_numpy())
    return UserContext(dataset_user_id=int(user_id), library=library, library_is_train=True)


# --------------------------------------------------------------------------- stage 1
def stage_questions() -> None:
    from engine.data import load_papers
    from engine.metadata import load_metadata

    provider = make_provider(get_agent_model(), AGENT_RPM)
    papers = load_papers()
    metadata = load_metadata()
    validation = load_split("val").sample(frac=1.0, random_state=SEED)
    train = load_split("train")
    library_sizes = train.groupby("user_id").size()
    used_users, used_papers, research = set(), set(), []
    for user_id, paper_id in zip(validation["user_id"], validation["paper_id"]):
        if len(research) == N_RESEARCH:
            break
        if user_id in used_users or paper_id in used_papers:
            continue
        abstract = clean_text(papers.at[paper_id, "abstract"])
        flag = metadata.at[paper_id, "is_retracted"] if metadata is not None else None
        retracted = flag is not None and not pd.isna(flag) and bool(flag)      # NA = unknown
        if len(abstract.split()) < MIN_ABSTRACT_WORDS or retracted:
            continue
        title = clean_text(papers.at[paper_id, "title"])
        try:
            generated = write_question(provider, title, abstract)
        except Exception as failure:  # one bad paper must not stop the set
            logger.warning("question for P%s failed: %s", paper_id, failure)
            continue
        if generated is None:
            continue
        evidence = str(generated.get("evidence_sentence", ""))
        research.append({
            "id": f"R{len(research) + 1:02d}", "kind": "research", "user_id": int(user_id),
            "library_size": int(library_sizes.get(user_id, 0)), "source_paper_id": int(paper_id),
            "source_title": title, "question": str(generated.get("question", "")).strip(),
            "reference_answer": str(generated.get("answer", "")).strip(), "evidence_sentence": evidence,
            "evidence_in_abstract": evidence[:60] in abstract,
        })
        used_users.add(user_id)
        used_papers.add(paper_id)
        print(f"{research[-1]['id']} P{paper_id}: {research[-1]['question']}")

    engine, _ = load_services()
    explain = []
    candidates = [u for u in validation["user_id"].drop_duplicates() if u not in used_users and library_sizes.get(u, 0) >= 5]
    for user_id in candidates[:N_EXPLAIN]:
        items, _ = engine.recommend(user_context(user_id, train), k=1)
        paper_id = items[0].paper_id
        explain.append({"id": f"E{len(explain) + 1:02d}", "kind": "explain", "user_id": int(user_id),
                        "library_size": int(library_sizes[user_id]), "source_paper_id": int(paper_id),
                        "source_title": clean_text(papers.at[paper_id, "title"]),
                        "question": f"Why was P{paper_id} recommended to me?"})
    unanswerable = [{"id": f"U{index + 1:02d}", "kind": "unanswerable", "user_id": explain[index]["user_id"],
                     "question": question} for index, question in enumerate(UNANSWERABLE)]
    write_json(QUESTIONS_PATH, {
        "note": "Validation users only. Research questions were written by the LLM from one held-out "
                "validation paper each (evidence_sentence is copied from its abstract); review before use.",
        "generator_model": provider.model, "seed": SEED, "questions": research + explain + unanswerable})
    print(f"{len(research)} research, {len(explain)} explain, {len(unanswerable)} unanswerable -> {QUESTIONS_PATH}")


def get_agent_model() -> str:
    from backend.app.core.config import get_settings

    return get_settings().llm_model


# --------------------------------------------------------------------------- stage 2
class RecordingToolbox:
    """Wraps the live toolbox and remembers every paper a tool returned (the citable set)."""

    def __init__(self, toolbox) -> None:
        self.toolbox = toolbox
        self.returned: list[int] = []

    def __getattr__(self, name):
        attribute = getattr(self.toolbox, name)
        if name not in ("search_papers", "recommend", "explain", "get_profile", "get_trends"):
            return attribute

        def call(*args, **kwargs):
            result = attribute(*args, **kwargs)
            self.returned += [chunk.paper_id for chunk in result.citable if chunk.paper_id not in self.returned]
            return result
        return call


def run_turn(service, user, question: dict, llm) -> dict:
    """One Assistant turn as the API runs it, with timing that excludes the pacing wait."""
    from backend.app.services.chat import EngineToolbox
    from engine.agent import Agent

    toolbox = RecordingToolbox(EngineToolbox(service, user))
    waited_before = llm.limiter.waited_seconds if llm else 0.0
    retries_before = len(llm.retries) if llm else 0
    answer = Agent(toolbox, llm).run(question["question"])
    waited = (llm.limiter.waited_seconds - waited_before) if llm else 0.0
    return {
        "answer": answer.text, "mode": answer.mode, "cited_ids": [c["paper_id"] for c in answer.cited],
        "returned_ids": toolbox.returned, "steps": [{"name": s.name, "args": s.args, "summary": s.summary} for s in answer.steps],
        "refused": answer.refused, "uncited": answer.uncited, "removed_ids": answer.removed_ids,
        "fallback_reason": answer.fallback_reason, "llm_calls": answer.llm_calls,
        "seconds": round(answer.seconds - waited, 3), "pacing_wait_seconds": round(waited, 2),
        "retries": (llm.retries[retries_before:] if llm else []),
    }


def stage_run() -> None:
    questions = read_json(QUESTIONS_PATH)["questions"]
    llm = make_provider(get_agent_model(), AGENT_RPM)
    engine, service = load_services(llm)
    train = load_split("train")
    previous = {row["id"]: row for row in read_json(ANSWERS_PATH)["rows"]} if ANSWERS_PATH.exists() else {}

    # Encoder cost, paid once by the first dense query.
    started = time.perf_counter()
    service.retriever.retrieve("warm-up", method="dense")
    encoder = {"first_query_seconds": round(time.perf_counter() - started, 2), "load_seconds": service.encoder.load_seconds,
               "memory_mb": service.encoder.memory_mb}

    rows = []
    for question in questions:
        row = dict(previous.get(question["id"], question))
        row.update({key: question[key] for key in question})
        if question["kind"] == "research":
            ranks = {}
            for method in ("bm25", "dense", "hybrid"):
                hits = service.retriever.retrieve(question["question"], RetrievalFilters(), k=100, method=method)
                ids = [hit.chunk.paper_id for hit in hits]
                ranks[method] = ids.index(question["source_paper_id"]) + 1 if question["source_paper_id"] in ids else None
            row["retrieval_rank"] = ranks
        user = user_context(question["user_id"], train)
        if "extractive" not in row:
            row["extractive"] = run_turn(service, user, question, None)
        if "llm" not in row or row["llm"].get("mode") != "llm":
            try:
                row["llm"] = run_turn(service, user, question, llm)
            except Exception as failure:  # keep what we have; the stage can be rerun
                logger.warning("%s failed: %s", question["id"], failure)
        if question["kind"] == "explain":
            row["evidence"] = service.agent(user).toolbox.explain(question["source_paper_id"]).content
        rows.append(row)
        status = row.get("llm", {})
        print(f"{question['id']} {status.get('mode')} {status.get('seconds')}s cited={status.get('cited_ids')} "
              f"ranks={row.get('retrieval_rank')}")
        write_json(ANSWERS_PATH, {"agent_model": llm.model, "encoder": encoder, "rows": rows})


# --------------------------------------------------------------------------- stage 2b
def retrieval_summary(ranks: list[dict]) -> dict:
    """Recall@8 and MRR of the source paper for each retrieval method."""
    return {method: {"recall_at_8": round(float(np.mean([r[method] is not None and r[method] <= 8 for r in ranks])), 3),
                     "mrr": round(float(np.mean([1 / r[method] if r[method] else 0.0 for r in ranks])), 3)}
            for method in ("bm25", "dense", "hybrid")}


def stage_paraphrased() -> None:
    """Retrieval only (no LLM): the reworded questions written by hand in assistant_eval_paraphrased.json.

    Also records each question's word overlap with its source paper (share of the question's
    BM25 terms found in the title, and in the title + abstract), to show the wording was avoided.
    """
    payload = read_json(PARAPHRASED_PATH)
    _, service = load_services()
    analyzer = service.retriever.bm25.vectorizer.build_analyzer()
    for question in payload["questions"]:
        ranks = {}
        for method in ("bm25", "dense", "hybrid"):
            hits = service.retriever.retrieve(question["question"], RetrievalFilters(), k=100, method=method)
            ids = [hit.chunk.paper_id for hit in hits]
            ranks[method] = ids.index(question["source_paper_id"]) + 1 if question["source_paper_id"] in ids else None
        chunk = service.chunks[question["source_paper_id"]]
        terms = set(analyzer(question["question"]))
        question["retrieval_rank"] = ranks
        question["term_overlap_title"] = round(len(terms & set(analyzer(chunk.title))) / max(len(terms), 1), 3)
        question["term_overlap_text"] = round(len(terms & set(analyzer(chunk.text))) / max(len(terms), 1), 3)
        print(question["id"], ranks, question["term_overlap_title"], question["term_overlap_text"])
    payload["retrieval"] = retrieval_summary([q["retrieval_rank"] for q in payload["questions"]])
    write_json(PARAPHRASED_PATH, payload)
    print(json.dumps(payload["retrieval"], indent=2))


# --------------------------------------------------------------------------- stage 3
def stage_judge() -> None:
    from engine.data import load_papers

    payload = read_json(ANSWERS_PATH)
    judge = make_provider(JUDGE_MODEL, JUDGE_RPM)
    papers = load_papers()
    for row in payload["rows"]:
        answer = row.get("llm")
        if not answer or answer.get("mode") != "llm" or "judge" in row:
            continue
        sentences = answer_sentences(answer["answer"])
        numbered = "\n".join(f"{index + 1}. {sentence}" for index, sentence in enumerate(sentences))
        try:
            if row["kind"] == "explain":
                prompt = f"Evidence JSON:\n{json.dumps(row['evidence'])}\n\nAnswer sentences:\n{numbered}"
                row["judge"] = ask_json(judge, FAITHFULNESS_JUDGE_PROMPT, prompt)
            elif answer["cited_ids"]:
                cited = sorted({paper for sentence in sentences for paper in cited_in(sentence)})
                sources = "\n\n".join(f"P{paper}: {clean_text(papers.at[paper, 'title'])}\n{clean_text(papers.at[paper, 'abstract'])}"
                                      for paper in cited)
                prompt = f"Papers:\n{sources}\n\nAnswer sentences:\n{numbered}"
                row["judge"] = ask_json(judge, CITATION_JUDGE_PROMPT, prompt)
            else:
                continue
        except Exception as failure:
            logger.warning("judge failed on %s: %s", row["id"], failure)
            continue
        row["judge_sentences"] = sentences
        print(f"{row['id']} judged: {[v.get('verdict') for v in row['judge'].get('verdicts', [])]}")
        payload["judge_model"] = judge.model
        write_json(ANSWERS_PATH, payload)


# --------------------------------------------------------------------------- stage 4
def citation_pairs(row: dict) -> list[dict]:
    """Every (sentence, cited paper) pair of an answer with the judge's verdict (None = not judged)."""
    sentences = row.get("judge_sentences") or answer_sentences(row["llm"]["answer"])
    verdicts = {(v.get("sentence"), str(v.get("paper", "")).lstrip("P")): v.get("verdict")
                for v in row.get("judge", {}).get("verdicts", [])}
    pairs = []
    for index, sentence in enumerate(sentences, start=1):
        for paper in dict.fromkeys(cited_in(sentence)):
            pairs.append({"sentence": index, "paper": paper, "verdict": verdicts.get((index, str(paper)))})
    return pairs


def stage_summary() -> None:
    payload = read_json(ANSWERS_PATH)
    rows = payload["rows"]
    research = [r for r in rows if r["kind"] == "research"]
    explain = [r for r in rows if r["kind"] == "explain"]
    unanswerable = [r for r in rows if r["kind"] == "unanswerable"]
    llm_rows = [r for r in rows if r.get("llm", {}).get("mode") == "llm"]

    retrieval = retrieval_summary([r["retrieval_rank"] for r in research])
    paraphrased = read_json(PARAPHRASED_PATH).get("retrieval") if PARAPHRASED_PATH.exists() else None
    retrieval_interpretation = None
    if paraphrased:
        retrieval_interpretation = (
            f"The 40 LLM-written questions reuse the abstracts' words, so BM25 leads there (R@8 {retrieval['bm25']['recall_at_8']}); "
            f"on 20 hand-paraphrased questions BM25 falls to {paraphrased['bm25']['recall_at_8']}, dense gets "
            f"{paraphrased['dense']['recall_at_8']} and the hybrid {paraphrased['hybrid']['recall_at_8']}, "
            "so fusing both lists is the safer choice when users do not know the paper's wording.")

    pairs = [pair for r in research if r.get("llm", {}).get("mode") == "llm" for pair in citation_pairs(r)]
    judged = [p for p in pairs if p["verdict"] in ("supported", "partially", "not_supported")]
    citation = {
        "answers": sum(1 for r in research if r.get("llm", {}).get("mode") == "llm"),
        "answers_judged": sum(1 for r in research if "judge" in r),
        "pairs": len(pairs), "judged": len(judged),
        "precision_strict": round(np.mean([p["verdict"] == "supported" for p in judged]), 3) if judged else None,
        "precision_lenient": round(np.mean([p["verdict"] in ("supported", "partially") for p in judged]), 3) if judged else None,
        "source_paper_retrieved": round(np.mean([r["source_paper_id"] in r["llm"]["returned_ids"] for r in research if "llm" in r]), 3),
        "source_paper_cited": round(np.mean([r["source_paper_id"] in r["llm"]["cited_ids"] for r in research if "llm" in r]), 3),
        "answers_uncited": int(sum(r["llm"]["uncited"] for r in research if "llm" in r)),
        "citations_removed_by_post_check": int(sum(len(r["llm"]["removed_ids"]) for r in llm_rows)),
    }

    faithful_labels, numbers_ok, explain_tool_used = [], [], []
    for r in explain:
        if r.get("llm", {}).get("mode") != "llm":
            continue
        explain_tool_used.append(any(step["name"] == "explain" for step in r["llm"]["steps"]))
        faithful_labels += [v.get("verdict") for v in r.get("judge", {}).get("verdicts", [])]
        allowed = evidence_numbers(r["evidence"]) | {float(r["source_paper_id"])}
        numbers_ok.append(all(number in allowed for number in numbers_in(r["llm"]["answer"])))
    claims = [label for label in faithful_labels if label in ("supported", "not_supported")]
    faithfulness = {"answers": len(numbers_ok), "answers_judged": sum(1 for r in explain if "judge" in r),
                    "used_explain_tool": int(sum(explain_tool_used)),
                    "claims": len(claims),
                    "faithfulness": round(np.mean([label == "supported" for label in claims]), 3) if claims else None,
                    "answers_all_numbers_in_evidence": int(sum(numbers_ok))}
    if EXPLAIN_HANDCHECK_PATH.exists():
        labels = read_json(EXPLAIN_HANDCHECK_PATH)["labels"]
        claims_by_hand = sum(label["claims"] for label in labels)
        faithfulness["by_hand"] = {"checked_by": EXPLAIN_HANDCHECK_BY, "answers": len(labels), "claims": claims_by_hand,
                                   "faithfulness": round(1 - sum(label["unsupported"] for label in labels) / claims_by_hand, 3)}

    # A refusal may name the closest papers ("the papers cover X [P1]"), which the system prompt allows.
    refusal = {"questions": len(unanswerable),
               "llm_refused": int(sum(r["llm"]["refused"] for r in unanswerable if "llm" in r)),
               "llm_refusals_citing_related_papers": int(sum(r["llm"]["refused"] and bool(r["llm"]["cited_ids"])
                                                             for r in unanswerable if "llm" in r)),
               "extractive_refused": int(sum(r["extractive"]["refused"] for r in unanswerable))}
    refusal["llm_refusal_rate"] = round(refusal["llm_refused"] / len(unanswerable), 3)
    refusal["extractive_refusal_rate"] = round(refusal["extractive_refused"] / len(unanswerable), 3)
    false_refusals = int(sum(r["llm"]["refused"] for r in research if "llm" in r))

    llm_seconds = [r["llm"]["seconds"] for r in llm_rows]
    extractive_seconds = [r["extractive"]["seconds"] for r in rows]
    latency = {"llm_turn_p50_s": percentile(llm_seconds, 50), "llm_turn_p95_s": percentile(llm_seconds, 95),
               "llm_calls_per_turn_mean": round(float(np.mean([r["llm"]["llm_calls"] for r in llm_rows])), 2),
               "tool_calls_per_turn_mean": round(float(np.mean([len(r["llm"]["steps"]) for r in llm_rows])), 2),
               "turns_with_429_or_503_retry": int(sum(bool(r["llm"]["retries"]) for r in llm_rows)),
               "extractive_turn_p50_s": percentile(extractive_seconds, 50),
               "extractive_turn_p95_s": percentile(extractive_seconds, 95), "turns": len(llm_rows)}

    handcheck = None
    if HANDCHECK_PATH.exists():
        labels = read_json(HANDCHECK_PATH)["labels"]
        pairs_by_key = {(r["id"], p["sentence"], p["paper"]): p["verdict"] for r in research if "judge" in r
                        for p in citation_pairs(r)}
        hand = [(label["verdict"], pairs_by_key.get((label["id"], label["sentence"], label["paper"]))) for label in labels]
        both = [(h, j) for h, j in hand if j is not None]
        handcheck = {"checked_by": HANDCHECK_BY, "answers": len({label["id"] for label in labels}), "pairs": len(hand),
                     "precision_strict_by_hand": round(np.mean([h == "supported" for h, _ in hand]), 3),
                     "precision_lenient_by_hand": round(np.mean([h in ("supported", "partially") for h, _ in hand]), 3),
                     "pairs_also_judged": len(both),
                     "author_verified_answers": AUTHOR_VERIFIED, "author_agreement": "5/5"}
        # Agreement only where the judge gave a verdict (judging may stop early on the free-tier quota).
        if both:
            handcheck["agreement_with_judge"] = round(np.mean([h == j for h, j in both]), 3)
            handcheck["agreement_supported_or_not"] = round(np.mean([(h == "not_supported") == (j == "not_supported")
                                                                     for h, j in both]), 3)

    summary = {"split": "validation users only (test split locked)", "agent_model": payload["agent_model"],
               "judge_model": payload.get("judge_model"), "n_questions": {"research": len(research), "explain": len(explain),
                                                                         "unanswerable": len(unanswerable)},
               "retrieval": retrieval, "retrieval_paraphrased": paraphrased,
               "retrieval_interpretation": retrieval_interpretation,
               "citations": citation, "citations_hand_check": handcheck,
               "explain_faithfulness": faithfulness, "refusal": refusal, "false_refusals_on_research": false_refusals,
               "latency": latency, "encoder": payload["encoder"]}
    write_json(SUMMARY_PATH, summary)
    write_handcheck_sheet(research[:N_HANDCHECK])
    print(json.dumps(summary, indent=2))


def write_handcheck_sheet(rows: list[dict]) -> None:
    """The 15 answers to check by hand: each sentence, its citations, the judge's verdicts."""
    from engine.data import load_papers

    papers = load_papers()
    lines = ["# Assistant evaluation: 15 answers checked by hand", "",
             "Each (sentence, cited paper) pair, the LLM judge's verdict, and the hand verdict "
             "(reports/assistant_eval_handcheck.json).", "", f"Checked by: {HANDCHECK_BY}.", ""]
    labels = {}
    if HANDCHECK_PATH.exists():
        labels = {(label["id"], label["sentence"], label["paper"]): label for label in read_json(HANDCHECK_PATH)["labels"]}
    for row in rows:
        lines += [f"## {row['id']}: {row['question']}", "",
                  f"Source paper P{row['source_paper_id']}: {row['source_title']}", "", "Answer:", ""]
        lines += [f"> {line}" for line in row["llm"]["answer"].split("\n")] + [""]
        sentences = row.get("judge_sentences") or answer_sentences(row["llm"]["answer"])
        lines += ["| # | sentence | paper | judge | hand |", "|---|---|---|---|---|"]
        for pair in citation_pairs(row):
            hand = labels.get((row["id"], pair["sentence"], pair["paper"]), {})
            sentence = sentences[pair["sentence"] - 1].replace("|", "/")
            lines.append(f"| {pair['sentence']} | {sentence} | P{pair['paper']} | {pair['verdict']} | "
                         f"{hand.get('verdict', '')} {('- ' + hand['note']) if hand.get('note') else ''} |")
        cited = sorted({pair["paper"] for pair in citation_pairs(row)})
        for paper in cited:
            lines += ["", f"P{paper} abstract: {clean_text(papers.at[paper, 'abstract'])[:900]}"]
        lines.append("")
    HANDCHECK_SHEET.write_text("\n".join(lines))


STAGES = {"questions": stage_questions, "run": stage_run, "paraphrased": stage_paraphrased, "judge": stage_judge, "summary": stage_summary}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "researchhub.engine", "adapters", "faiss", "backend.app.services.chat", "engine.agent"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        sys.exit(f"usage: python -m pipeline.eval_assistant {{{'|'.join(STAGES)}}}")
    STAGES[sys.argv[1]]()
