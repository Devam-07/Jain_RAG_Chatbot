from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def _get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def semantic_similarity(expected: str, actual: str) -> float:
    model = _get_embedding_model()
    embeddings = model.encode([expected, actual], normalize_embeddings=True)
    return float(embeddings[0] @ embeddings[1])
