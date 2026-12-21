#!/bin/sh
# Start command of the API container: check the mounted files, migrate the database, run the API.
set -e

for file in artifacts/als_model.npz artifacts/hybrid_weights.json artifacts/itemknn_topk.npz \
            artifacts/specter2.faiss artifacts/specter2_embeddings.npy artifacts/tfidf_matrix.npz \
            artifacts/tfidf_vectorizer.joblib artifacts/topics_kmeans.json \
            data/processed/papers.parquet data/processed/citations.parquet data/splits/train.parquet; do
    if [ ! -r "$file" ]; then
        echo "ERROR: $file is missing. Build data/ and artifacts/ first: README.md, 'Reproduce the ML pipeline'." >&2
        exit 1
    fi
done

alembic -c backend/alembic.ini upgrade head

# nginx (the web service) sends the visitor's address in X-Forwarded-For; the login rate limit needs it.
# exec: uvicorn replaces the shell, so it receives "docker stop" and shuts down cleanly.
exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips '*'
