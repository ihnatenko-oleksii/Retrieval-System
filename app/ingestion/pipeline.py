"""Document ingestion pipeline with incremental SHA-256 change detection."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.chunking.contextual import ContextualEnricher
from app.chunking.splitter import get_splitter
from app.core.config import settings
from app.core.models import Chunk
from app.generation.llm_client import LLMClient
from app.ingestion.loaders import get_loader

logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute a streaming SHA-256 hex digest for a file on disk."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class IngestionSyncReport:
    files_added: int = 0
    files_modified: int = 0
    files_unchanged: int = 0
    files_deleted: int = 0
    chunks_added: int = 0
    chunks_deleted: int = 0
    total_files_tracked: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class IngestionManifest:
    """Persistent JSON manifest mapping relative file_name -> {sha256, chunk_ids, ...}."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.files: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.files = {}
            return
        try:
            with self.path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("files"), dict):
                self.files = data["files"]
            else:
                self.files = {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load ingestion manifest %s (%s); starting fresh.", self.path, exc)
            self.files = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": datetime.now(UTC).isoformat(),
            "files": self.files,
        }
        fd, tmp_path = tempfile.mkstemp(dir=self.path.parent, prefix=".manifest.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            os.replace(tmp_path, self.path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise


class IngestionPipeline:
    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        contextual_mode: str | None = None,
        llm_client: LLMClient | None = None,
    ):
        self.splitter = get_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        resolved_mode = settings.contextual_retrieval_mode if contextual_mode is None else contextual_mode
        self.contextual_enricher = ContextualEnricher(mode=resolved_mode, llm_client=llm_client)

    def _discover_supported_files(self, directory_path: str) -> dict[str, str]:
        """Return mapping of normalized relative `file_name` -> absolute `file_path`."""
        base_dir = os.path.abspath(directory_path)
        discovered: dict[str, str] = {}
        for root, _, files in os.walk(base_dir):
            for file in sorted(files):
                if file.startswith("."):
                    continue
                file_path = os.path.join(root, file)
                if not get_loader(file_path):
                    logger.info("Skipping unsupported file: %s", file_path)
                    continue
                rel_path = os.path.relpath(os.path.abspath(file_path), base_dir).replace(os.sep, "/")
                discovered[rel_path] = file_path
        return discovered

    def process_file(self, file_path: str, base_dir: str) -> list[Chunk]:
        loader = get_loader(file_path)
        if not loader:
            return []
        chunks: list[Chunk] = []
        documents = loader.load(file_path)
        for doc in documents:
            # Store a stable, eval-friendly identifier in `file_name`.
            abs_path = os.path.abspath(doc.metadata.file_path)
            rel_path = os.path.relpath(abs_path, base_dir)
            doc.metadata.file_name = rel_path.replace(os.sep, "/")
            doc_chunks = self.splitter.split_document(doc)
            doc_chunks = self.contextual_enricher.enrich_chunks(doc, doc_chunks)
            chunks.extend(doc_chunks)
        return chunks

    def process_directory(self, directory_path: str) -> list[Chunk]:
        base_dir = os.path.abspath(directory_path)
        all_chunks: list[Chunk] = []
        for _rel_name, file_path in self._discover_supported_files(directory_path).items():
            try:
                all_chunks.extend(self.process_file(file_path, base_dir))
                logger.info("Successfully processed: %s", file_path)
            except Exception as e:
                logger.error("Error processing %s: %s", file_path, e)
        return all_chunks

    @staticmethod
    def _delete_file_chunks(vector_store: Any, bm25_store: Any, file_name: str, chunk_ids: list[str]) -> int:
        deleted_count = len(chunk_ids)
        if chunk_ids and hasattr(vector_store, "delete_by_ids"):
            vector_store.delete_by_ids(chunk_ids)
        elif hasattr(vector_store, "delete_by_file_name"):
            vector_store.delete_by_file_name(file_name)

        if chunk_ids and hasattr(bm25_store, "delete_by_ids"):
            bm25_store.delete_by_ids(chunk_ids)
        elif hasattr(bm25_store, "delete_by_file_name"):
            bm25_store.delete_by_file_name(file_name)
        return deleted_count

    def sync_directory(
        self,
        directory_path: str,
        vector_store: Any,
        bm25_store: Any,
        *,
        manifest_path: str | Path | None = None,
        full_rebuild: bool = False,
    ) -> IngestionSyncReport:
        """Incrementally sync a directory into vector and BM25 stores using SHA-256 hashes.

        - Unchanged files (identical SHA-256) are skipped without re-embedding.
        - Modified files have their old chunks deleted and new chunks upserted.
        - Added files are loaded, chunked, and upserted.
        - Removed files have their chunks deleted from both stores and manifest.
        """
        base_dir = os.path.abspath(directory_path)
        manifest = IngestionManifest(manifest_path or settings.ingestion_manifest_path)
        discovered = self._discover_supported_files(base_dir)
        report = IngestionSyncReport()

        # 1. Delete chunks for files removed from disk
        removed_files = sorted(set(manifest.files) - set(discovered))
        for file_name in removed_files:
            old_entry = manifest.files.get(file_name) or {}
            old_ids = list(old_entry.get("chunk_ids") or [])
            report.chunks_deleted += self._delete_file_chunks(vector_store, bm25_store, file_name, old_ids)
            manifest.files.pop(file_name, None)
            report.files_deleted += 1

        # 2. Classify discovered files into unchanged / added / modified
        chunks_to_add: list[Chunk] = []
        pending_manifest_updates: dict[str, dict[str, Any]] = {}

        for file_name, file_path in discovered.items():
            file_hash = compute_file_sha256(file_path)
            existing = manifest.files.get(file_name)
            if not full_rebuild and existing and existing.get("sha256") == file_hash:
                report.files_unchanged += 1
                continue

            is_modified = existing is not None
            try:
                file_chunks = self.process_file(file_path, base_dir)
            except Exception as e:
                logger.error("Error processing %s: %s", file_path, e)
                continue

            if is_modified:
                old_ids = list((existing or {}).get("chunk_ids") or [])
                report.chunks_deleted += self._delete_file_chunks(vector_store, bm25_store, file_name, old_ids)
                report.files_modified += 1
            else:
                report.files_added += 1

            chunks_to_add.extend(file_chunks)
            pending_manifest_updates[file_name] = {
                "sha256": file_hash,
                "file_path": file_path,
                "chunk_ids": [chunk.id for chunk in file_chunks],
                "chunk_count": len(file_chunks),
                "updated_at": datetime.now(UTC).isoformat(),
            }

        # 3. Upsert all added/modified chunks once into both stores
        if chunks_to_add:
            vector_store.add_chunks(chunks_to_add)
            bm25_store.add_chunks(chunks_to_add)
            report.chunks_added = len(chunks_to_add)

        # 4. Commit manifest only after store operations succeed
        manifest.files.update(pending_manifest_updates)
        manifest.save()
        report.total_files_tracked = len(manifest.files)
        return report
