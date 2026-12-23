#!/usr/bin/env bash
# Builds dist/researchhub_data_artifacts.zip: the data and fitted models that are not in git, ready to upload to Drive.
#
#   bash scripts/package_submission.sh        (from anywhere; paths are relative to the repository root)
#
# Included : data/processed, data/splits, data/enriched (without the API cache), artifacts, and the two venue
#            rankings in data/external (CORE, SCImago; not in git: redistribution is not clearly allowed).
# Excluded : .env and any other secret file; data/raw (CiteULike-a can be cloned again from GitHub);
#            data/enriched/openalex_raw.jsonl (the raw OpenAlex API responses: a download checkpoint that nothing
#            downstream reads; openalex.parquet holds everything the pipeline and the API use);
#            artifacts/hf (the Hugging Face SPECTER2 weights, about 430 MB: re-downloaded by
#            `python -m pipeline.fetch_assistant_models`); artifacts/attribution_cache.jsonl (a resumable cache of
#            pipeline/eval_attribution.py, whose results are in reports/token_attribution_eval.json); .gitkeep placeholders.
# After unzipping at the repository root and running `python -m pipeline.fetch_assistant_models` (the Assistant's dense
# retrieval and the word attribution need it), `docker compose up -d` and pipeline/seed_db.py work without re-running the pipeline.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/dist/researchhub_data_artifacts.zip"
INCLUDED=(data/processed data/splits data/enriched data/external artifacts)

cd "$ROOT"
for folder in "${INCLUDED[@]}"; do
  [ -d "$folder" ] || { echo "missing $folder: run the pipeline first (see README)" >&2; exit 1; }
done

mkdir -p dist
rm -f "$OUT"
zip -q -r -X "$OUT" "${INCLUDED[@]}" \
  -x 'data/enriched/openalex_raw.jsonl' \
  -x 'artifacts/hf/*' -x 'artifacts/attribution_cache.jsonl' \
  -x '*/.gitkeep' -x 'data/external/README.md' -x '*.env' -x '*/.env*' -x '*__pycache__*' -x '*.DS_Store'

# Refuse to ship an archive that contains a secret file.
if unzip -Z1 "$OUT" | grep -E '(^|/)\.env|secret|credential' >/dev/null; then
  echo "the archive contains a file that looks like a secret; nothing to upload" >&2
  rm -f "$OUT"
  exit 1
fi

echo "files per folder:"
unzip -Z1 "$OUT" | grep -v '/$' | awk -F/ '{ if ($1 == "data") print $1 "/" $2; else print $1 }' | sort | uniq -c
echo "uncompressed: $(unzip -l "$OUT" | tail -1 | awk '{ printf "%.1f MB", $1 / 1048576 }')"
echo "archive: ${OUT#"$ROOT"/} — $(du -h "$OUT" | cut -f1) ($(stat -c %s "$OUT") bytes)"
