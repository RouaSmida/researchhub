"""ResearchHub recommendation engine: pure-Python scorers shared by the offline pipeline and the API.

No web code lives here. The pipeline (pipeline/*.py) fits and evaluates these models; the FastAPI
backend will later import the same classes and load the fitted artifacts from artifacts/.

Every strategy implements the Recommender interface from engine.base:
    fit(train) -> self
    score(user_id) -> np.ndarray of shape (N_PAPERS,)   higher = more relevant
    recommend(user_id, k, exclude_seen=True) -> np.ndarray of paper_ids
"""

from engine.base import Recommender

__all__ = ["Recommender"]
