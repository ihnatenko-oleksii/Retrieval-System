"""Isolated experimental retrieval components (Phases 3-5).

Production retrieval lives in `app/retrieval/retriever.py` and `app/retrieval/fusion.py`.
This package encapsulates opt-in experimental retrieval extensions (query rewriting,
expansion, PRF, adaptive routing, Native BGE-M3, LTR, and MMR diversity) so the core
retrieval path stays concise and easy to maintain.
"""

from experiments.retrieval_pipeline import ExperimentalRetrievalPipeline, ResolvedRetrievalParams

__all__ = ["ExperimentalRetrievalPipeline", "ResolvedRetrievalParams"]
