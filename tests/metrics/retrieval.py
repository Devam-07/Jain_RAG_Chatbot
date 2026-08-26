def _is_relevant(chunk_text: str, relevant_substrings: list[str]) -> bool:
    lowered = chunk_text.lower()
    return any(substring.lower() in lowered for substring in relevant_substrings)


def precision_at_k(retrieved_chunks: list[str], relevant_substrings: list[str], k: int) -> float:
    top_k = retrieved_chunks[:k]
    if not top_k:
        return 0.0
    relevant_count = sum(1 for chunk in top_k if _is_relevant(chunk, relevant_substrings))
    return relevant_count / k


def recall_at_k(
    retrieved_chunks: list[str],
    relevant_substrings: list[str],
    k: int,
    total_relevant_in_corpus: int,
) -> float:
    if total_relevant_in_corpus <= 0:
        return 0.0
    top_k = retrieved_chunks[:k]
    relevant_count = sum(1 for chunk in top_k if _is_relevant(chunk, relevant_substrings))
    return relevant_count / total_relevant_in_corpus


def first_relevant_rank(retrieved_chunks: list[str], relevant_substrings: list[str]) -> int | None:
    for index, chunk in enumerate(retrieved_chunks, start=1):
        if _is_relevant(chunk, relevant_substrings):
            return index
    return None


def reciprocal_rank(retrieved_chunks: list[str], relevant_substrings: list[str]) -> float:
    rank = first_relevant_rank(retrieved_chunks, relevant_substrings)
    if rank is None:
        return 0.0
    return 1.0 / rank


def macro_average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
