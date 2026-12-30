"""Reranking backends: CrossEncoder, Qwen3 Reranker, FlashRank ONNX, and ColBERT MaxSim."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder

from app.core.config import settings

logger = logging.getLogger(__name__)


DEFAULT_QWEN3_RERANKER_INSTRUCTION = (
    "Given a technical support or engineering question, retrieve passages that directly answer the question "
    "or contain the necessary implementation details."
)


class RerankerUnavailable(RuntimeError):
    """Raised when an explicitly requested reranker cannot load or infer."""


class Qwen3RerankerModel:
    """Small Transformers implementation of the official Qwen3 reranker recipe."""

    def __init__(
        self,
        model_name: str,
        *,
        instruction: str = DEFAULT_QWEN3_RERANKER_INSTRUCTION,
        max_length: int = 8192,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(model_name).eval()
        except Exception as exc:
            raise RerankerUnavailable(
                f"Qwen3 reranker {model_name} failed to load: {type(exc).__name__}: {exc}"
            ) from exc

        self.model_name = model_name
        self.instruction = instruction
        self.max_length = max_length
        self.device = next(self.model.parameters()).device
        self.true_token_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.false_token_id = self.tokenizer.convert_tokens_to_ids("no")
        if self.true_token_id is None or self.false_token_id is None:
            raise RerankerUnavailable(f"Qwen3 reranker {model_name} has no yes/no scorer tokens")

        prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            'Note that the answer can only be "yes" or "no".<|im_end|>\n'
            "<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)

    @staticmethod
    def _format_pair(instruction: str, query: str, document: str) -> str:
        return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"

    def _process_inputs(self, texts: list[str]) -> Any:
        inputs = self.tokenizer(
            texts,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens),
        )
        for index, input_ids in enumerate(inputs["input_ids"]):
            inputs["input_ids"][index] = self.prefix_tokens + input_ids + self.suffix_tokens
        padded = self.tokenizer.pad(inputs, padding=True, return_tensors="pt")
        return {key: value.to(self.device) for key, value in padded.items()}

    def predict(
        self,
        pairs: list[tuple[str, str]] | list[list[str]],
        *,
        batch_size: int = 16,
    ) -> np.ndarray:
        scores: list[float] = []
        try:
            with self._torch.inference_mode():
                for start in range(0, len(pairs), batch_size):
                    batch_pairs = pairs[start : start + batch_size]
                    texts = [
                        self._format_pair(self.instruction, str(query), str(document))
                        for query, document in batch_pairs
                    ]
                    inputs = self._process_inputs(texts)
                    logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :]
                    selected = logits[:, [self.false_token_id, self.true_token_id]]
                    probabilities = self._torch.log_softmax(selected, dim=1)[:, 1].exp()
                    scores.extend(float(score) for score in probabilities.detach().cpu())
        except Exception as exc:
            raise RerankerUnavailable(
                f"Qwen3 reranker {self.model_name} inference failed: {type(exc).__name__}: {exc}"
            ) from exc
        return np.asarray(scores, dtype=np.float32)


class FlashRankRerankerModel:
    """Fast CPU-friendly ONNX reranker via optional `flashrank` package."""

    def __init__(self, model_name: str = "ms-marco-MiniLM-L-12-v2") -> None:
        try:
            from flashrank import Ranker, RerankRequest

            self._request_cls = RerankRequest
            self.ranker = Ranker(model_name=model_name)
            self.model_name = model_name
        except Exception as exc:
            raise RerankerUnavailable(
                f"FlashRank reranker {model_name} unavailable (install optional 'flashrank'): "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def predict(self, pairs: list[tuple[str, str]] | list[list[str]]) -> np.ndarray:
        if not pairs:
            return np.asarray([], dtype=np.float32)
        query = str(pairs[0][0])
        passages = [{"id": idx, "text": str(doc)} for idx, (_, doc) in enumerate(pairs)]
        results = self.ranker.rerank(self._request_cls(query=query, passages=passages))
        scores = np.zeros(len(pairs), dtype=np.float32)
        for item in results:
            scores[int(item["id"])] = float(item["score"])
        return scores


class ColBERTMaxSimRerankerModel:
    """Lightweight late-interaction ColBERT MaxSim reranker using Transformers token embeddings.

    Works with `answerdotai/answerai-colbert-small-v1` or any encoder checkpoint without
    requiring heavy external ColBERT indexing frameworks.
    """

    def __init__(
        self,
        model_name: str = "answerdotai/answerai-colbert-small-v1",
        *,
        max_length: int = 512,
    ) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._torch = torch
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(device).eval()
            self.model_name = model_name
            self.max_length = max_length
            self.device = next(self.model.parameters()).device
        except Exception as exc:
            raise RerankerUnavailable(
                f"ColBERT MaxSim reranker {model_name} failed to load: {type(exc).__name__}: {exc}"
            ) from exc

    def _encode_tokens(self, texts: list[str]) -> tuple[Any, Any]:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with self._torch.inference_mode():
            outputs = self.model(**encoded)
            hidden = outputs.last_hidden_state
            normed = self._torch.nn.functional.normalize(hidden, p=2, dim=-1)
        return normed, encoded["attention_mask"]

    @staticmethod
    def maxsim_score(query_emb: np.ndarray, doc_emb: np.ndarray, query_mask: np.ndarray, doc_mask: np.ndarray) -> float:
        """Compute ColBERT MaxSim: sum_i max_j (q_i . d_j) over valid non-padding tokens."""
        q_valid = query_emb[query_mask.astype(bool)]
        d_valid = doc_emb[doc_mask.astype(bool)]
        if q_valid.size == 0 or d_valid.size == 0:
            return 0.0
        sim_matrix = q_valid @ d_valid.T
        return float(sim_matrix.max(axis=1).sum())

    def predict(self, pairs: list[tuple[str, str]] | list[list[str]]) -> np.ndarray:
        if not pairs:
            return np.asarray([], dtype=np.float32)
        query = str(pairs[0][0])
        docs = [str(doc) for _, doc in pairs]
        q_emb, q_mask = self._encode_tokens([query])
        d_emb, d_mask = self._encode_tokens(docs)
        q_np = q_emb[0].detach().cpu().numpy()
        q_mask_np = q_mask[0].detach().cpu().numpy()
        d_np = d_emb.detach().cpu().numpy()
        d_mask_np = d_mask.detach().cpu().numpy()
        scores = [
            self.maxsim_score(q_np, d_np[i], q_mask_np, d_mask_np[i])
            for i in range(len(docs))
        ]
        return np.asarray(scores, dtype=np.float32)


class Reranker:
    def __init__(
        self,
        model_name: str | None = None,
        force_load: bool = False,
        backend: str | None = None,
    ):
        self.model_name = model_name or settings.reranker_model
        self.backend = (backend or settings.reranker_backend or "auto").strip().lower()
        self.model = None
        if settings.reranker_on or force_load:
            self._load_model()

    def _resolved_backend(self) -> str:
        if self.backend != "auto":
            return self.backend
        lower = self.model_name.lower()
        if lower.startswith("qwen/qwen3-reranker"):
            return "qwen3"
        if "colbert" in lower:
            return "colbert"
        if lower.startswith("flashrank:") or lower in {"ms-marco-tinybert-l-2-v2", "ms-marco-minilm-l-12-v2"}:
            return "flashrank"
        return "cross_encoder"

    def _is_strict_backend(self) -> bool:
        return self._resolved_backend() in {"qwen3", "colbert", "flashrank"}

    def _load_model(self):
        if self.model is not None:
            return
        resolved = self._resolved_backend()
        try:
            if resolved == "qwen3":
                self.model = Qwen3RerankerModel(self.model_name)
                logger.info("Loaded Transformers Qwen3 reranker: %s", self.model_name)
            elif resolved == "flashrank":
                clean_name = self.model_name.removeprefix("flashrank:")
                self.model = FlashRankRerankerModel(clean_name)
                logger.info("Loaded FlashRank ONNX reranker: %s", clean_name)
            elif resolved == "colbert":
                self.model = ColBERTMaxSimRerankerModel(self.model_name)
                logger.info("Loaded ColBERT MaxSim reranker: %s", self.model_name)
            else:
                self.model = CrossEncoder(self.model_name, max_length=512)
                logger.info("Loaded CrossEncoder reranker: %s", self.model_name)
        except Exception as e:
            logger.error("Failed to load reranker %s (%s): %s", self.model_name, resolved, e)
            if self._is_strict_backend():
                if isinstance(e, RerankerUnavailable):
                    raise
                raise RerankerUnavailable(
                    f"{resolved} reranker {self.model_name} failed to load: {type(e).__name__}: {e}"
                ) from e

    def _backend_label(self) -> str:
        resolved = self._resolved_backend()
        return {"qwen3": "Qwen3", "colbert": "ColBERT", "flashrank": "FlashRank"}.get(resolved, resolved)

    def rerank(
        self,
        query: str,
        retrieved_chunks: list[tuple[str, dict, float]],
        top_n: int | None = None,
        enabled: bool | None = None,
    ) -> list[tuple[str, dict, float]]:
        rerank_enabled = settings.reranker_on if enabled is None else bool(enabled)
        if not rerank_enabled or not retrieved_chunks:
            return retrieved_chunks[:top_n] if top_n else retrieved_chunks

        if self.model is None:
            self._load_model()
        if self.model is None:
            if self._is_strict_backend():
                raise RerankerUnavailable(f"{self._backend_label()} reranker {self.model_name} is unavailable")
            return retrieved_chunks[:top_n] if top_n else retrieved_chunks

        if top_n is None:
            top_n = settings.rerank_top_n

        contents = [chunk[0] for chunk in retrieved_chunks]
        query_document_pairs = [[query, content] for content in contents]

        try:
            scores = self.model.predict(query_document_pairs)

            scored_chunks = []
            for i, chunk in enumerate(retrieved_chunks):
                content, meta, _ = chunk
                scored_chunks.append((content, meta, float(scores[i])))

            reranked = sorted(scored_chunks, key=lambda x: x[2], reverse=True)
            return reranked[:top_n]
        except Exception as e:
            logger.error("Reranking failed: %s", e)
            if self._is_strict_backend():
                if isinstance(e, RerankerUnavailable):
                    raise
                raise RerankerUnavailable(
                    f"{self._backend_label()} reranker {self.model_name} inference failed: {type(e).__name__}: {e}"
                ) from e
            return retrieved_chunks[:top_n] if top_n else retrieved_chunks
