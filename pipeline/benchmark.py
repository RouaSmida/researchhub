"""System performance of ResearchHub: response time, throughput, memory and scalability.

Each part is a subcommand and merges its results into reports/performance.json, so the parts can be
run one after another (never at the same time: they would compete for the CPU and distort each other).

  python pipeline/benchmark.py engine        response time of the engine alone (no HTTP): scoring,
                                             re-ranking and explanation, p50/p95/p99, 200 users per mode
  python pipeline/benchmark.py http          /recommendations over HTTP, 200 calls per mode (one API worker),
                                             plus the API's resident memory at startup
  python pipeline/benchmark.py loadtest      Locust (loadtest/locustfile.py) with 1 and 4 uvicorn workers and
                                             10 / 50 / 100 users: requests/second, p95, memory under load
  python pipeline/benchmark.py memory        in-memory size of each loaded artifact, and its size on disk
  python pipeline/benchmark.py scalability   25/50/75/100% of the users, then of the papers: fit time per
                                             model, scoring latency, model memory and VAL NDCG@10

The http and loadtest parts start their own API on port 8011 with RATE_LIMIT_ENABLED=false (set only in
that process's environment; the default stays on) and stop it afterwards. They need the database (docker
compose up -d db). Every request of a mode uses a different demo user, so each one is a first request
(the SPECTER2 interest centroids of a user are computed on first use and then cached).

Scalability: nested random subsets (seed 42, 25% inside 50% inside 75%). Users: train and val keep the
chosen users only. Papers: every paper outside the subset disappears from the catalogue, the
interactions and the candidates. Ids are re-indexed to 0..n-1, so the models really are smaller. The
models keep their VAL-chosen settings (ALS parameters, hybrid weights). NDCG@10 is computed on up to
1,000 VAL users of the subset that still have train papers (seed 42); with fewer papers there are fewer candidates, so accuracy
naturally rises and is NOT comparable across paper sizes as "quality".
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # make `engine` and `backend` importable

from engine import data as engine_data  # noqa: E402
from engine import metrics  # noqa: E402
from engine.data import ARTIFACTS_DIR, REPORTS_DIR, items_by_user, load_cold_papers, load_split  # noqa: E402

PERFORMANCE_PATH = REPORTS_DIR / "performance.json"
SEED = 42
N_CALLS = 200
WARMUP_CALLS = 30
LATENCY_MODES = ("interest", "diversity", "discovery")
BENCH_PORT = 8011
LOAD_USERS = (10, 50, 100)
LOAD_WORKERS = (1, 4)
LOAD_SECONDS = 40
SCALE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
SCALE_EVAL_USERS = 1_000
SCALE_LATENCY_USERS = 200
MB = 2 ** 20


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def merge_report(key: str, value: dict) -> None:
    """Write one part into reports/performance.json, keeping the other parts."""
    report = json.loads(PERFORMANCE_PATH.read_text()) if PERFORMANCE_PATH.exists() else {}
    report[key] = value | {"measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    report["machine"] = machine_info()
    PERFORMANCE_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved '{key}' in {PERFORMANCE_PATH.relative_to(REPO_ROOT)}")


def machine_info() -> dict:
    meminfo = Path("/proc/meminfo").read_text().split("\n")[0].split()
    return {"cpu_count": os.cpu_count(), "memory_gb": round(int(meminfo[1]) / 2 ** 20, 1),
            "python": sys.version.split()[0], "platform": sys.platform}


def percentiles(values_ms: list[float]) -> dict:
    values = np.asarray(values_ms, dtype=np.float64)
    return {"p50_ms": float(np.percentile(values, 50)), "p95_ms": float(np.percentile(values, 95)),
            "p99_ms": float(np.percentile(values, 99)), "mean_ms": float(values.mean()), "n": int(len(values))}


def rss_mb(pid: int) -> float:
    """Resident memory of one process (VmRSS), in MB."""
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def process_tree(pid: int) -> list[int]:
    """pid and all its descendants (uvicorn workers are children of the supervisor)."""
    out = subprocess.run(["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True).stdout.split()
    children = [int(c) for c in out]
    return [pid] + [p for child in children for p in process_tree(child)]


def tree_rss_mb(pid: int) -> float:
    total = 0.0
    for p in process_tree(pid):
        try:
            total += rss_mb(p)
        except FileNotFoundError:
            pass
    return total


def demo_users(n: int, offset: int = 0) -> list[int]:
    """Distinct dataset users with a train library, the same for every run (seed 42)."""
    users = np.random.default_rng(SEED).permutation(engine_data.N_USERS)
    return users[offset: offset + n].tolist()


def nbytes_of(*objects) -> int:
    """Bytes of numpy arrays and scipy sparse matrices."""
    total = 0
    for obj in objects:
        if hasattr(obj, "data") and hasattr(obj, "indptr"):
            total += obj.data.nbytes + obj.indices.nbytes + obj.indptr.nbytes
        elif isinstance(obj, np.ndarray):
            total += obj.nbytes
    return total


# --------------------------------------------------------------------------- #
# Engine latency (no HTTP)
# --------------------------------------------------------------------------- #
def bench_engine() -> None:
    """Scoring (candidate table of the 4 generators), re-ranking (mode) and explanation (10 items)."""
    from backend.app.services.engine import EngineService, UserContext
    engine = EngineService()
    reranker = engine.rerankers["hybrid"]
    original_candidates = reranker.candidates
    scoring_ms: list[float] = []

    def timed_candidates(*args, **kwargs):
        started = time.perf_counter()
        table = original_candidates(*args, **kwargs)
        scoring_ms.append((time.perf_counter() - started) * 1000)
        return table
    reranker.candidates = timed_candidates

    result = {"users_per_mode": N_CALLS, "k": 10, "strategy": "hybrid", "engine_load_seconds": round(engine.load_seconds, 1)}
    for position, mode in enumerate(LATENCY_MODES):
        total, scoring, reranking, explaining, end_to_end = [], [], [], [], []
        for user_id in demo_users(N_CALLS, offset=position * N_CALLS):
            library = np.sort(engine.hybrid.seen_items(user_id)).astype(np.int64)
            user = UserContext(user_id, library, library_is_train=True)
            scoring_ms.clear()
            started = time.perf_counter()
            items, _ = engine.recommend(user, 10, "hybrid", mode)
            recommend_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            for item in items:
                engine.explain(user, item)
            explain_ms = (time.perf_counter() - started) * 1000
            scoring.append(sum(scoring_ms))
            reranking.append(recommend_ms - sum(scoring_ms))
            explaining.append(explain_ms)
            total.append(recommend_ms)
            end_to_end.append(recommend_ms + explain_ms)
        result[mode] = {"scoring": percentiles(scoring), "reranking": percentiles(reranking),
                        "explanation": percentiles(explaining), "recommend": percentiles(total),
                        "total": percentiles(end_to_end)}
        print(f"  {mode:<10} scoring p50 {result[mode]['scoring']['p50_ms']:6.1f} ms | re-rank p50 "
              f"{result[mode]['reranking']['p50_ms']:6.1f} | explain p50 {result[mode]['explanation']['p50_ms']:6.1f} | "
              f"total p50/p95/p99 {result[mode]['total']['p50_ms']:.1f} / {result[mode]['total']['p95_ms']:.1f} / "
              f"{result[mode]['total']['p99_ms']:.1f} ms")
    merge_report("latency_engine", result)


# --------------------------------------------------------------------------- #
# A benchmark API process
# --------------------------------------------------------------------------- #
class BenchmarkApi:
    """uvicorn on port 8011 with the rate limit off in ITS environment only; stopped on exit."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.log = Path(tempfile.mkdtemp(prefix="bench_api_")) / "uvicorn.log"

    def __enter__(self) -> "BenchmarkApi":
        env = os.environ | {"RATE_LIMIT_ENABLED": "false", "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(REPO_ROOT),
                            "API_WORKERS": str(self.workers)}      # sizes the startup connection-budget check
        command = [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1",
                   "--port", str(BENCH_PORT), "--workers", str(self.workers), "--log-level", "warning"]
        self.handle = self.log.open("w")
        self.process = subprocess.Popen(command, cwd=REPO_ROOT, env=env, stdout=self.handle, stderr=subprocess.STDOUT)
        started = time.perf_counter()
        while time.perf_counter() - started < 300:
            if self.process.poll() is not None:
                raise RuntimeError(f"the API stopped while starting, see {self.log}")
            loaded = self.log.read_text().count("RATE LIMITING IS OFF")      # one line per worker, at startup
            if loaded >= self.workers and self._healthy():
                time.sleep(3 if self.workers == 1 else 10)                  # let every worker finish loading
                if self._healthy():
                    self.startup_seconds = time.perf_counter() - started
                    return self
            time.sleep(1)
        raise TimeoutError(f"the API did not start in 300 s, see {self.log}")

    def _healthy(self) -> bool:
        import httpx
        try:
            return httpx.get(f"http://127.0.0.1:{BENCH_PORT}/api/v1/health", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False

    def rss_mb(self) -> float:
        return tree_rss_mb(self.process.pid)

    def __exit__(self, *exc) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.handle.close()


def access_header(user_id: int) -> dict:
    from backend.app.core.security import create_token
    from backend.app.db.models import User
    return {"Authorization": f"Bearer {create_token(User(id=user_id, role='researcher'), 'access')}"}


def bench_http() -> None:
    """/recommendations?mode=... over HTTP, one call per user, 200 users per mode, one worker, after 30 warm-up calls."""
    import httpx
    result = {"calls_per_mode": N_CALLS, "warmup_calls": WARMUP_CALLS, "workers": 1, "k": 10}
    with BenchmarkApi(workers=1) as api:
        result["startup_seconds"] = round(api.startup_seconds, 1)
        result["rss_at_startup_mb"] = round(api.rss_mb(), 1)
        with httpx.Client(base_url=f"http://127.0.0.1:{BENCH_PORT}/api/v1", timeout=60) as client:
            for user_id in demo_users(WARMUP_CALLS, offset=6 * N_CALLS):         # not measured: DB pool, caches
                mode = LATENCY_MODES[user_id % len(LATENCY_MODES)]
                client.get(f"/recommendations?mode={mode}&k=10", headers=access_header(user_id)).raise_for_status()
            for position, mode in enumerate(LATENCY_MODES):
                client_ms, server_ms = [], []
                for user_id in demo_users(N_CALLS, offset=(3 + position) * N_CALLS):
                    started = time.perf_counter()
                    response = client.get(f"/recommendations?mode={mode}&k=10", headers=access_header(user_id))
                    client_ms.append((time.perf_counter() - started) * 1000)
                    response.raise_for_status()
                    server_ms.append(float(response.headers["X-Response-Time"].removesuffix("ms")))
                result[mode] = {"client": percentiles(client_ms), "server": percentiles(server_ms)}
                print(f"  {mode:<10} client p50/p95/p99 {result[mode]['client']['p50_ms']:.1f} / "
                      f"{result[mode]['client']['p95_ms']:.1f} / {result[mode]['client']['p99_ms']:.1f} ms")
        result["rss_after_calls_mb"] = round(api.rss_mb(), 1)
    print(f"  RSS at startup {result['rss_at_startup_mb']:.0f} MB, after {3 * N_CALLS} calls {result['rss_after_calls_mb']:.0f} MB")
    merge_report("latency_http", result)


# --------------------------------------------------------------------------- #
# Load test
# --------------------------------------------------------------------------- #
def run_locust(users: int, api: BenchmarkApi) -> dict:
    """One headless Locust run; RSS of the API sampled every second while it runs."""
    prefix = Path(tempfile.mkdtemp(prefix="locust_")) / "run"
    command = [str(Path(sys.executable).with_name("locust")), "-f", str(REPO_ROOT / "loadtest/locustfile.py"),
               "--headless", "--host", f"http://127.0.0.1:{BENCH_PORT}", "-u", str(users), "-r", str(users),
               "--run-time", f"{LOAD_SECONDS}s", "--reset-stats", "--csv", str(prefix), "--only-summary",
               "--loglevel", "WARNING"]
    process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    peak_rss = api.rss_mb()
    while process.poll() is None:
        peak_rss = max(peak_rss, api.rss_mb())
        time.sleep(1)
    with open(f"{prefix}_stats.csv") as handle:
        rows = {row["Name"]: row for row in csv.DictReader(handle)}
    total = rows["Aggregated"]
    by_endpoint = {name: {"requests": int(row["Request Count"]), "failures": int(row["Failure Count"]),
                          "rps": float(row["Requests/s"]), "p50_ms": float(row["50%"]), "p95_ms": float(row["95%"])}
                   for name, row in rows.items() if name != "Aggregated"}
    return {"users": users, "seconds": LOAD_SECONDS, "requests": int(total["Request Count"]),
            "failures": int(total["Failure Count"]), "rps": float(total["Requests/s"]),
            "p50_ms": float(total["50%"]), "p95_ms": float(total["95%"]), "p99_ms": float(total["99%"]),
            "peak_rss_mb": round(peak_rss, 1), "by_endpoint": by_endpoint}


def bench_loadtest() -> None:
    result = {"mix": {"recommendations": 0.60, "paper_detail": 0.25, "search": 0.15},
              "think_time_seconds": [0.5, 1.5], "runs": []}
    for workers in LOAD_WORKERS:
        with BenchmarkApi(workers=workers) as api:
            rss_start = round(api.rss_mb(), 1)
            for users in LOAD_USERS:
                run = run_locust(users, api) | {"workers": workers, "rss_at_startup_mb": rss_start}
                result["runs"].append(run)
                print(f"  workers {workers} users {users:>3}: {run['rps']:6.1f} req/s  p95 {run['p95_ms']:7.0f} ms  "
                      f"failures {run['failures']}  peak RSS {run['peak_rss_mb']:.0f} MB")
    merge_report("throughput", result)


# --------------------------------------------------------------------------- #
# Artifact memory
# --------------------------------------------------------------------------- #
def bench_memory() -> None:
    """Bytes of every loaded artifact, as the API holds it, and the size of its file."""
    from backend.app.services.engine import EngineService
    engine = EngineService()
    tfidf = engine.generators["tfidf"]
    itemknn, als = engine.generators["itemknn"], engine.generators["als"]
    in_memory = {
        "TF-IDF (paper matrix, its transpose, user profiles)": nbytes_of(tfidf.paper_vectors, tfidf.paper_vectors_t,
                                                                         tfidf.user_profiles),
        "SPECTER2 embeddings": nbytes_of(engine.embeddings),
        "SPECTER2 centred copy (MMR, explanations)": nbytes_of(engine.similarity_vectors),
        "FAISS index (flat inner product)": engine.faiss_index.ntotal * engine.faiss_index.d * 4,
        "ItemKNN top-100 neighbours": nbytes_of(itemknn.neighbors),
        "ALS factors (users + papers)": nbytes_of(als.user_factors, als.item_factors),
        "Train user-item matrix": nbytes_of(engine.hybrid.train_matrix),
    }
    files = {"TF-IDF": ["tfidf_matrix.npz", "tfidf_vectorizer.joblib"], "SPECTER2 embeddings": ["specter2_embeddings.npy"],
             "FAISS index": ["specter2.faiss"], "ItemKNN": ["itemknn_topk.npz"], "ALS": ["als_model.npz"]}
    on_disk = {name: round(sum((ARTIFACTS_DIR / f).stat().st_size for f in names) / MB, 1) for name, names in files.items()}
    result = {"in_memory_mb": {name: round(size / MB, 1) for name, size in in_memory.items()},
              "on_disk_mb": on_disk, "engine_process_rss_mb": round(rss_mb(os.getpid()), 1)}
    for name, size in result["in_memory_mb"].items():
        print(f"  {name:<52} {size:8.1f} MB")
    print(f"  this process (engine loaded, no web server): {result['engine_process_rss_mb']:.0f} MB")
    merge_report("memory", result)


# --------------------------------------------------------------------------- #
# Scalability
# --------------------------------------------------------------------------- #
def subsample(fraction: float, axis: str, train: pd.DataFrame, val: pd.DataFrame, n_users: int, n_papers: int):
    """Nested subset of users or papers, re-indexed to 0..n-1. Returns (train, val, kept user ids, kept paper ids)."""
    users, papers = np.arange(n_users), np.arange(n_papers)
    order = np.random.default_rng(SEED).permutation(n_users if axis == "users" else n_papers)
    kept = np.sort(order[: int(round(fraction * len(order)))])
    if axis == "users":
        users = kept
    else:
        papers = kept
    user_index = pd.Series(np.arange(len(users)), index=users)
    paper_index = pd.Series(np.arange(len(papers)), index=papers)

    def reindex(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame[frame["user_id"].isin(users) & frame["paper_id"].isin(papers)]
        return pd.DataFrame({"user_id": user_index.loc[frame["user_id"]].to_numpy(),
                             "paper_id": paper_index.loc[frame["paper_id"]].to_numpy()})
    return reindex(train), reindex(val), users, papers


def scale_one(fraction: float, axis: str, train_all, val_all, texts, embeddings, twins_pairs, choices) -> dict:
    """Fit the four generators and the hybrid on one subset and measure them."""
    from engine.cf_als import AlsRecommender
    from engine.cf_itemknn import ItemKnnRecommender
    from engine.content_semantic import Specter2Recommender
    from engine.content_tfidf import TfidfRecommender
    from engine.duplicates import Twins
    from engine.hybrid import HybridRecommender

    train, val, users, papers = subsample(fraction, axis, train_all, val_all, engine_data.N_USERS, engine_data.N_PAPERS)
    full = (engine_data.N_USERS, engine_data.N_PAPERS)
    engine_data.N_USERS, engine_data.N_PAPERS = len(users), len(papers)      # shapes of the user-item matrix
    try:
        paper_index = pd.Series(np.arange(len(papers)), index=papers)
        both_kept = np.isin(twins_pairs, papers).all(axis=1)
        twins = Twins(paper_index.loc[twins_pairs[both_kept].ravel()].to_numpy().reshape(-1, 2))
        cold = np.intersect1d(load_cold_papers(), papers)
        warm_mask = np.ones(len(papers), dtype=bool)
        warm_mask[paper_index.loc[cold].to_numpy()] = False

        models = {"TF-IDF": TfidfRecommender([texts[p] for p in papers]),
                  "SPECTER2": Specter2Recommender(embeddings[papers]),
                  "ItemKNN": ItemKnnRecommender(), "ALS": AlsRecommender(**choices["als"])}
        fit_seconds = {}
        for name, model in models.items():
            model.twins = twins
            started = time.perf_counter()
            model.fit(train)
            fit_seconds[name] = time.perf_counter() - started
        hybrid = HybridRecommender({"tfidf": models["TF-IDF"], "specter2": models["SPECTER2"],
                                    "itemknn": models["ItemKNN"], "als": models["ALS"]}, choices["hybrid_weights"])
        hybrid.twins = twins
        hybrid.fit(train)
        models["Hybrid"] = hybrid

        val_by_user = items_by_user(val)
        with_library = set(train["user_id"].unique().tolist())       # a paper subset can empty a library
        eval_users = sorted(u for u in val_by_user if u in with_library)
        rng = np.random.default_rng(SEED)
        if len(eval_users) > SCALE_EVAL_USERS:
            eval_users = sorted(rng.choice(eval_users, SCALE_EVAL_USERS, replace=False).tolist())
        result = {"axis": axis, "fraction": fraction, "n_users": len(users), "n_papers": len(papers),
                  "train_pairs": len(train), "eval_users": len(eval_users), "models": {}}
        for name, model in models.items():
            latencies, ndcg = [], []
            for position, user_id in enumerate(eval_users):
                started = time.perf_counter()
                ranked = model.recommend(user_id, 10, candidate_mask=warm_mask)
                if position < SCALE_LATENCY_USERS:
                    latencies.append((time.perf_counter() - started) * 1000)
                ndcg.append(metrics.accuracy_at_k(ranked, set(val_by_user[user_id].tolist()), 10)["NDCG"])
            fit = sum(fit_seconds.values()) if name == "Hybrid" else fit_seconds[name]
            result["models"][name] = {"fit_seconds": round(fit, 3), "score_ms_mean": float(np.mean(latencies)),
                                      "score_ms_p95": float(np.percentile(latencies, 95)),
                                      "memory_mb": round(model.artifact_nbytes() / MB, 2), "val_ndcg@10": float(np.mean(ndcg))}
        return result
    finally:
        engine_data.N_USERS, engine_data.N_PAPERS = full


def fitted_exponents(points: list[dict]) -> dict:
    """Slope of log(cost) vs log(size) per model and measure: cost ~ size^slope."""
    exponents = {}
    for axis in ("users", "papers"):
        rows = [p for p in points if p["axis"] == axis]
        size = np.log([r["n_users" if axis == "users" else "n_papers"] for r in rows])
        for model in rows[0]["models"]:
            for measure in ("fit_seconds", "score_ms_mean", "memory_mb"):
                values = np.array([r["models"][model][measure] for r in rows], dtype=np.float64)
                if (values > 0).all():
                    exponents.setdefault(axis, {}).setdefault(model, {})[measure] = round(
                        float(np.polyfit(size, np.log(values), 1)[0]), 2)
    return exponents


def bench_scalability() -> None:
    from engine.data import load_papers, paper_texts
    from engine.duplicates import load_twins
    from final_test import frozen_choices                    # the VAL-chosen settings, frozen
    train, val = load_split("train"), load_split("val")
    texts = paper_texts(load_papers())
    embeddings = np.load(ARTIFACTS_DIR / "specter2_embeddings.npy")
    twins_pairs = load_twins().pairs
    choices = frozen_choices()
    points = []
    for axis in ("users", "papers"):
        for fraction in SCALE_FRACTIONS:
            started = time.perf_counter()
            point = scale_one(fraction, axis, train, val, texts, embeddings, twins_pairs, choices)
            points.append(point)
            summary = "  ".join(f"{name} fit {m['fit_seconds']:.1f}s score {m['score_ms_mean']:.1f}ms "
                                f"NDCG {m['val_ndcg@10']:.3f}" for name, m in point["models"].items())
            print(f"  {axis:<6} {fraction:>4.0%} ({point['n_users']} users, {point['n_papers']} papers, "
                  f"{time.perf_counter() - started:.0f}s): {summary}")
    merge_report("scalability", {"fractions": list(SCALE_FRACTIONS), "seed": SEED, "eval_users_max": SCALE_EVAL_USERS,
                                 "points": points, "fitted_exponents": fitted_exponents(points),
                                 "note": "ALS fit uses all CPU cores (implicit); scoring is single-threaded."})


PARTS = {"engine": bench_engine, "http": bench_http, "loadtest": bench_loadtest, "memory": bench_memory,
         "scalability": bench_scalability}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="System performance benchmarks (see the module docstring).")
    parser.add_argument("parts", nargs="+", choices=list(PARTS))
    for part in parser.parse_args().parts:
        print(f"\n== {part}")
        PARTS[part]()
