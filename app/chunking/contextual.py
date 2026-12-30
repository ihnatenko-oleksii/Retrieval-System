"""Contextual Retrieval enrichment for chunks (zero-cost structural & cached LLM situational context)."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from app.core.models import Chunk, Document
from app.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)

VALID_CONTEXTUAL_MODES = frozenset({"none", "structural", "llm"})


def extract_document_title(document: Document) -> str:
    """Derive a clean human-readable document title from its first H1 heading or filename."""
    match = re.search(r"(?m)^#\s+(.+?)\s*$", document.content or "")
    if match:
        return match.group(1).strip()
    name = document.metadata.file_name or document.metadata.file_path or "Document"
    stem = Path(os.path.basename(name)).stem
    return stem.replace("_", " ").replace("-", " ").strip() or "Document"


def build_structural_prefix(document_title: str, heading_path: str | None) -> str:
    """Build a zero-cost structural breadcrumb prefix for a chunk."""
    clean_title = (document_title or "Document").strip()
    clean_heading = (heading_path or "").strip()
    if clean_heading and clean_heading.casefold() != clean_title.casefold():
        return f"[Document: {clean_title} | Section: {clean_heading}]"
    return f"[Document: {clean_title}]"


class ContextualEnricher:
    """Enriches chunks with structural breadcrumbs or cached Anthropic-style LLM situational context."""

    def __init__(
        self,
        mode: str = "none",
        *,
        llm_client: LLMClient | None = None,
        max_doc_chars: int = 8000,
    ) -> None:
        normalized_mode = (mode or "none").strip().lower()
        if normalized_mode not in VALID_CONTEXTUAL_MODES:
            raise ValueError(
                f"Unsupported contextual_retrieval_mode '{mode}'. Choose from: {sorted(VALID_CONTEXTUAL_MODES)}"
            )
        self.mode = normalized_mode
        self.llm_client = llm_client
        self.max_doc_chars = max_doc_chars

    def _generate_llm_context(self, document: Document, chunk: Chunk, fallback_prefix: str) -> str:
        if self.llm_client is None:
            self.llm_client = LLMClient()
        doc_excerpt = (document.content or "")[: self.max_doc_chars]
        prompt = (
            "<document>\n"
            f"{doc_excerpt}\n"
            "</document>\n"
            "Here is the chunk we want to situate within the whole document:\n"
            "<chunk>\n"
            f"{chunk.content}\n"
            "</chunk>\n"
            "Give a short, succinct context (1-2 sentences) to situate this chunk within the overall document "
            "for the purposes of improving search retrieval of the chunk. Answer only with the succinct context."
        )
        try:
            resp = self.llm_client.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=120,
                seed=1729,
                use_cache=True,
            )
            generated = resp.content.strip()
            if generated:
                return f"{fallback_prefix}\nContext: {generated}"
        except Exception as exc:
            logger.warning("LLM contextual prefix failed for %s; falling back to structural: %s", chunk.id, exc)
        return fallback_prefix

    def enrich_chunks(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        """Return chunks with contextual prefix prepended to `chunk.content` when enabled."""
        if self.mode == "none" or not chunks:
            return chunks

        doc_title = extract_document_title(document)
        enriched: list[Chunk] = []
        for chunk in chunks:
            heading_path = getattr(chunk.metadata, "heading_path", None)
            structural_prefix = build_structural_prefix(doc_title, heading_path)
            if self.mode == "llm":
                prefix = self._generate_llm_context(document, chunk, structural_prefix)
            else:
                prefix = structural_prefix

            raw_content = chunk.content
            new_content = f"{prefix}\n{raw_content}"
            updated_meta = chunk.metadata.model_copy(
                update={
                    "raw_content": raw_content,
                    "context_prefix": prefix,
                    "contextual_mode": self.mode,
                    "document_title": doc_title,
                }
            )
            enriched.append(
                Chunk(
                    id=chunk.id,
                    document_id=chunk.document_id,
                    content=new_content,
                    metadata=updated_meta,
                )
            )
        return enriched
