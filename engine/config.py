"""Engine settings that can change without code changes (environment variables)."""

from __future__ import annotations

import os

# Where paper topics come from:
#   "kmeans"   -> artifacts/topics_kmeans.json (k-means on SPECTER2; available now)
#   "openalex" -> data/enriched/openalex.parquet (subfield = topic, field = parent; after enrichment)
TOPIC_SOURCE = os.environ.get("RESEARCHHUB_TOPIC_SOURCE", "kmeans")
