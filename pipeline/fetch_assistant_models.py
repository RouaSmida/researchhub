"""Download the API's lazily loaded SPECTER2 models into artifacts/hf, so the container loads them offline.

    allenai/specter2_base          tokenizer, config and pytorch_model.bin (the base transformer)
    allenai/specter2_adhoc_query   the Assistant's query adapter (adapter_config.json + pytorch_adapter.bin)
    allenai/specter2               the proximity adapter that encoded the papers, for token attribution

artifacts/ is mounted read-only in the API container, which sets HF_HUB_CACHE=/app/artifacts/hf and
HF_HUB_OFFLINE=1 (docker-compose.yml): no download happens at run time, and nothing is written.
The base weights are pytorch_model.bin (440 MB; the repository has no safetensors file on main).

Run:  python -m pipeline.fetch_assistant_models
"""

from __future__ import annotations

from huggingface_hub import snapshot_download

from engine.content_semantic import BASE_MODEL, PROXIMITY_ADAPTER
from engine.data import ARTIFACTS_DIR
from engine.rag import ADHOC_QUERY_ADAPTER

CACHE_DIR = ARTIFACTS_DIR / "hf"
DOWNLOADS = {
    BASE_MODEL: ["config.json", "pytorch_model.bin", "tokenizer*", "special_tokens_map.json", "vocab.txt"],
    ADHOC_QUERY_ADAPTER: ["adapter_config.json", "pytorch_adapter.bin", "head_config.json"],
    PROXIMITY_ADAPTER: ["adapter_config.json", "pytorch_adapter.bin", "head_config.json"],
}


def main() -> None:
    for repo_id, patterns in DOWNLOADS.items():
        path = snapshot_download(repo_id, cache_dir=CACHE_DIR, allow_patterns=patterns)
        print(f"{repo_id} -> {path}")
    size = sum(f.stat().st_size for f in CACHE_DIR.rglob("*") if f.is_file() and not f.is_symlink())
    print(f"artifacts/hf: {size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
