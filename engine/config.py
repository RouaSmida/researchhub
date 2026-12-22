"""Engine settings that can change without code changes (environment variables)."""

from __future__ import annotations

import os

# Where paper topics come from:
#   "openalex" -> artifacts/topics_openalex.json (default): OpenAlex subfield = topic, field = parent,
#                 missing subfields inferred from SPECTER2 neighbours (pipeline/build_openalex.py)
#   "kmeans"   -> artifacts/topics_kmeans.json: k-means on SPECTER2 (still selectable for comparison)
TOPIC_SOURCE = os.environ.get("RESEARCHHUB_TOPIC_SOURCE") or "openalex"  # an empty value (copied .env.example) means the default
