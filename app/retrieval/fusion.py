"""Core score normalization, stable chunk identity, and rank/score fusion."""

from __future__ import annotations


def normalize_scores(
    results: list[tuple[str, dict, float]],
    invert: bool = False,
) -> list[tuple[str, dict, float]]:
    if not results:
        return []

    scores = [score for _, _, score in results]
    min_score, max_score = min(scores), max(scores)

    normalized: list[tuple[str, dict, float]] = []
    for content, meta, score in results:
        norm_score = 1.0 if max_score == min_score else (score - min_score) / (max_score - min_score)
        if invert and max_score != min_score:
            norm_score = 1.0 - norm_score
        normalized.append((content, meta, norm_score))

    return normalized


def chunk_identity(meta: dict | None, content: str) -> tuple:
    """
    Stable dedup key for a retrieved chunk. Prefer (file_path, chunk_index)
    from chunk metadata over raw content: two distinct chunks (different
    source, different position) can share identical or near-identical text
    (headers, boilerplate, short code snippets), and keying on content
    would silently collapse them into one result.
    """
    explicit_chunk_id = meta.get("chunk_id") if meta else None
    if explicit_chunk_id:
        return (explicit_chunk_id,)
    file_path = meta.get("file_path") if meta else None
    chunk_index = meta.get("chunk_index") if meta else None
    if file_path is not None and chunk_index is not None:
        return (file_path, chunk_index)
    return (content,)


def fuse_results(
    dense_results: list[tuple[str, dict, float]],
    sparse_results: list[tuple[str, dict, float]],
    *,
    dense_weight: float,
    sparse_weight: float,
    strategy: str,
    rrf_k: int = 60,
) -> list[list]:
    """Fuse dense and sparse candidate lists while preserving stable chunk identity."""
    combined_scores: dict[tuple, list] = {}
    if strategy == "weighted_linear":
        streams = (
            (normalize_scores(dense_results, invert=True), dense_weight),
            (normalize_scores(sparse_results), sparse_weight),
        )
        for results, weight in streams:
            for content, meta, score in results:
                key = chunk_identity(meta, content)
                if key not in combined_scores:
                    combined_scores[key] = [content, meta, 0.0]
                combined_scores[key][2] += score * weight
    else:
        weighted = strategy == "weighted_rrf"
        streams = (
            (dense_results, dense_weight if weighted else 1.0),
            (sparse_results, sparse_weight if weighted else 1.0),
        )
        for results, weight in streams:
            for rank, (content, meta, _) in enumerate(results, start=1):
                key = chunk_identity(meta, content)
                if key not in combined_scores:
                    combined_scores[key] = [content, meta, 0.0]
                combined_scores[key][2] += weight / (rrf_k + rank)

    return sorted(combined_scores.values(), key=lambda value: value[2], reverse=True)


def fuse_query_variants(
    streams: list[tuple[str, list[tuple[str, dict, float]], float]],
    *,
    strategy: str,
    rrf_k: int = 60,
) -> list[list]:
    """Fuse already-fused query rankings as a separate second stage."""
    if not streams:
        return []
    if len(streams) == 1:
        return [list(result) for result in streams[0][1]]

    combined_scores: dict[tuple, list] = {}
    if strategy == "weighted_linear":
        normalized_streams = [(label, normalize_scores(results), weight) for label, results, weight in streams]
        for _, results, weight in normalized_streams:
            for content, meta, score in results:
                key = chunk_identity(meta, content)
                if key not in combined_scores:
                    combined_scores[key] = [content, meta, 0.0]
                combined_scores[key][2] += score * weight
    else:
        weighted = strategy == "weighted_rrf"
        for _, results, weight in streams:
            effective_weight = weight if weighted else 1.0
            for rank, (content, meta, _) in enumerate(results, start=1):
                key = chunk_identity(meta, content)
                if key not in combined_scores:
                    combined_scores[key] = [content, meta, 0.0]
                combined_scores[key][2] += effective_weight / (rrf_k + rank)

    return sorted(combined_scores.values(), key=lambda value: value[2], reverse=True)
