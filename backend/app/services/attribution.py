"""Token attribution service: the lazily loaded Integrated Gradients model and the per-pair cache.

The model (SPECTER2 + proximity adapter, with torch) is loaded by the first attribution request of
a worker, never by the recommendation path. Results are cached in the token_attributions table,
shared by all workers and all users (an attribution depends only on the two papers).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import numpy as np
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from backend.app.db.models import TokenAttribution
from engine.attribution import Attribution, SimilarityAttributor, WordScore

if TYPE_CHECKING:
    from backend.app.services.engine import EngineService

_service_lock = threading.Lock()


def closest_library_paper(engine: EngineService, library: np.ndarray, paper_id: int) -> tuple[int, float] | None:
    """The library paper with the highest centred SPECTER2 cosine (as the similar_paper rule), not the paper itself."""
    others = library[library != paper_id]
    if len(others) == 0:
        return None
    similarities = engine.similarity_vectors[others] @ engine.similarity_vectors[paper_id]
    best = int(np.argmax(similarities))
    return int(others[best]), float(similarities[best])


def utf16_offset(text: str, index: int) -> int:
    """A Python (code point) offset as a JavaScript (UTF-16 code unit) offset."""
    return len(text[:index].encode("utf-16-le")) // 2


class AttributionService:
    """One per worker: the attributor plus the database cache."""

    def __init__(self, engine: EngineService) -> None:
        self.engine = engine
        self.attributor = SimilarityAttributor(engine.embeddings)

    def status(self) -> dict:
        return {"loaded": self.attributor.loaded, "load_seconds": self.attributor.load_seconds,
                "memory_mb": None if self.attributor.memory_mb is None else round(self.attributor.memory_mb, 1),
                "steps": self.attributor.steps}

    def get(self, db: Session, paper_id: int, library_paper_id: int, title: str,
            abstract: str) -> tuple[Attribution, bool]:
        """(attribution, cached): from the table, or computed now and stored."""
        row = db.scalar(select(TokenAttribution).where(TokenAttribution.paper_id == paper_id,
                                                       TokenAttribution.library_paper_id == library_paper_id))
        if row is not None:
            result = dict(row.result)
            return Attribution(**{**result, "words": [WordScore(**word) for word in result["words"]]}), True
        attribution = self.attributor.attribute(paper_id, title, abstract, library_paper_id,
                                                self.engine.embeddings[library_paper_id])
        db.execute(insert(TokenAttribution).values(paper_id=paper_id, library_paper_id=library_paper_id,
                                                   result=attribution.to_dict(), seconds=attribution.seconds)
                   .on_conflict_do_nothing())
        db.commit()
        return attribution, False


def get_attribution_service(app) -> AttributionService:
    """The process's AttributionService, built on first use."""
    with _service_lock:
        service = getattr(app.state, "attribution_service", None)
        if service is None:
            service = AttributionService(app.state.engine)
            app.state.attribution_service = service
        return service
