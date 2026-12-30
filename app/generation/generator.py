"""Grounded answer generator with confidence-gated abstention and citation verification."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import ollama

from app.core.config import settings
from app.generation.llm_client import LLMClient
from app.generation.verifier import ABSTENTION_RESPONSE, AbstentionGate, CitationVerifier

logger = logging.getLogger(__name__)


class Generator:
    def __init__(
        self,
        model_name: str | None = None,
        provider: str | None = None,
        llm_client: LLMClient | None = None,
        *,
        abstention_enabled: bool | None = None,
        abstention_min_score: float | None = None,
        abstention_min_overlap: float | None = None,
        verify_citations: bool | None = None,
        strip_unsupported: bool | None = None,
        use_llm_judge: bool = False,
        verifier: CitationVerifier | None = None,
    ):
        self.model_name = model_name or settings.llm_model
        self.provider = (provider or settings.llm_provider or "ollama").strip().lower()
        self.llm_client = llm_client or LLMClient(
            provider=self.provider,
            model=self.model_name,
            # Dynamic lookup preserves monkeypatching `app.generation.generator.ollama.chat` in tests.
            ollama_chat_fn=lambda **kw: ollama.chat(**kw),
        )
        self.abstention_enabled = (
            settings.abstention_enabled if abstention_enabled is None else bool(abstention_enabled)
        )
        self.abstention_gate = AbstentionGate(
            min_score=settings.abstention_min_score if abstention_min_score is None else float(abstention_min_score),
            min_lexical_overlap=(
                settings.abstention_min_overlap if abstention_min_overlap is None else float(abstention_min_overlap)
            ),
        )
        self.verify_citations = (
            settings.citation_verification_on if verify_citations is None else bool(verify_citations)
        )
        effective_strip = (
            settings.strip_unsupported_claims if strip_unsupported is None else bool(strip_unsupported)
        )
        self.verifier = verifier or CitationVerifier(
            strip_unsupported=effective_strip,
            llm_client=self.llm_client if use_llm_judge else None,
            use_llm_judge=use_llm_judge,
        )

    def _build_prompt(self, query: str, context: str) -> str:
        prompt = f"""
You are a knowledgeable and precise assistant. Your task is to answer the user's question based strictly on the provided context.

Context information is below, separated by source markers:
---------------------
{context}
---------------------

Instructions:
1. Answer the question using ONLY the provided context.
2. If the answer is not contained in the context, say "{ABSTENTION_RESPONSE}" Do not guess or make up information.
3. Every factual statement must include inline citations referencing the source number, like [1], [2], etc. Never cite a source number that is not listed above.
4. If the contexts are very different from each other, use the most relevant context to answer the question.

Question:
{query}

Answer:
"""
        return prompt.strip()

    def _safe_text(self, value) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            if "text" in value and isinstance(value["text"], str):
                return value["text"]
            return str(value)
        if isinstance(value, list):
            parts = []
            for v in value:
                text = self._safe_text(v)
                if text:
                    parts.append(text)
            return " ".join(parts).strip()
        return str(value)

    def _format_sources_and_messages(
        self,
        query: str,
        retrieved_chunks: list[tuple[str, dict, float]],
        chat_history: list[dict[str, str]] | None = None,
    ) -> tuple[list[dict], list[dict[str, str]]]:
        context_parts = []
        sources = []
        for i, (content, meta, dist) in enumerate(retrieved_chunks, start=1):
            source_name = meta.get("file_name", "Unknown Source")
            context_parts.append(f"--- Source [{i}]: {source_name} ---\n{content}\n")
            sources.append(
                {"source_id": i, "file_name": source_name, "distance": dist, "chunk_index": meta.get("chunk_index")}
            )

        context_text = "\n".join(context_parts)
        prompt = self._build_prompt(query, context_text)

        messages: list[dict[str, str]] = []
        if chat_history:
            for msg in chat_history[-4:]:
                role = msg.get("role")
                content = self._safe_text(msg.get("content"))
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": prompt})
        return sources, messages

    def generate_answer(
        self,
        query: str,
        retrieved_chunks: list[tuple[str, dict, float]],
        chat_history: list[dict[str, str]] | None = None,
    ) -> dict:
        """
        Generates a grounded answer from retrieved chunks with confidence-gated abstention
        and post-generation claim & citation verification.
        """
        if not retrieved_chunks:
            return {
                "final_answer": "No relevant context found to answer the question.",
                "retrieved_sources": [],
                "confidence_notes": "Low confidence due to missing context.",
                "abstained": True,
                "verification": {
                    "abstained": True,
                    "abstention_reason": "no_retrieved_chunks",
                    "faithfulness_score": 1.0,
                    "citation_precision": 1.0,
                    "citation_recall": 1.0,
                    "invalid_citations": [],
                    "unsupported_claims": [],
                    "claim_count": 0,
                    "supported_claim_count": 0,
                    "claims": [],
                    "judge_mode": "heuristic",
                },
            }

        sources, messages = self._format_sources_and_messages(query, retrieved_chunks, chat_history)

        if self.abstention_enabled:
            gate = self.abstention_gate.evaluate(query, retrieved_chunks)
            if gate.should_abstain:
                return {
                    "final_answer": ABSTENTION_RESPONSE,
                    "retrieved_sources": sources,
                    "confidence_notes": f"Abstained before generation: {gate.reason}.",
                    "abstained": True,
                    "verification": {
                        "abstained": True,
                        "abstention_reason": gate.reason,
                        "faithfulness_score": 1.0,
                        "citation_precision": 1.0,
                        "citation_recall": 1.0,
                        "invalid_citations": [],
                        "unsupported_claims": [],
                        "claim_count": 0,
                        "supported_claim_count": 0,
                        "claims": [],
                        "judge_mode": "gate",
                    },
                }

        generation_failed = False
        try:
            response = self.llm_client.chat(messages, model=self.model_name)
            answer = response.content
        except Exception as e:
            logger.error("Error during LLM generation: %s", e)
            answer = f"Error generating answer: {str(e)}"
            generation_failed = True

        provider_label = "local LLM" if self.llm_client.provider == "ollama" else f"{self.llm_client.provider} LLM"
        result: dict = {
            "final_answer": answer,
            "retrieved_sources": sources,
            "confidence_notes": f"Generated using {provider_label} with provided context.",
            "abstained": False,
        }

        if self.verify_citations and not generation_failed:
            verification = self.verifier.verify(answer, retrieved_chunks)
            result["abstained"] = verification.abstained
            result["verification"] = verification.to_dict()
            if self.verifier.strip_unsupported:
                result["final_answer"] = verification.verified_answer

        return result

    def stream_answer(
        self,
        query: str,
        retrieved_chunks: list[tuple[str, dict, float]],
        chat_history: list[dict[str, str]] | None = None,
    ) -> tuple[list[dict], Iterator[str], bool, str | None]:
        """Prepare a streaming generation response.

        Returns `(sources, token_iterator, pre_abstained, abstention_reason)`.
        """
        if not retrieved_chunks:
            return [], iter(["No relevant context found to answer the question."]), True, "no_retrieved_chunks"

        sources, messages = self._format_sources_and_messages(query, retrieved_chunks, chat_history)
        if self.abstention_enabled:
            gate = self.abstention_gate.evaluate(query, retrieved_chunks)
            if gate.should_abstain:
                return sources, iter([ABSTENTION_RESPONSE]), True, gate.reason

        return sources, self.llm_client.chat_stream(messages, model=self.model_name), False, None
