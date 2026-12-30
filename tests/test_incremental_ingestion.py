"""Unit tests for incremental SHA-256 ingestion and store deletion methods."""

from __future__ import annotations

from unittest.mock import MagicMock

from app.ingestion.pipeline import IngestionPipeline, compute_file_sha256
from app.vector_store.bm25_store import BM25Store
from app.vector_store.chroma_store import VectorStore
from tests.conftest import make_chunk


class FakeVectorStore:
    """In-memory VectorStore stub tracking stored chunks by ID for sync tests."""

    def __init__(self) -> None:
        self.chunks_by_id: dict[str, object] = {}
        self.add_calls: int = 0
        self.deleted_ids: list[str] = []

    def add_chunks(self, chunks):
        self.add_calls += 1
        for chunk in chunks:
            self.chunks_by_id[chunk.id] = chunk

    def delete_by_ids(self, ids: list[str]) -> int:
        for cid in ids:
            self.chunks_by_id.pop(cid, None)
            self.deleted_ids.append(cid)
        return len(ids)

    def delete_by_file_name(self, file_name: str) -> None:
        to_delete = [cid for cid, c in self.chunks_by_id.items() if c.metadata.file_name == file_name]
        self.delete_by_ids(to_delete)


class TestStoreDeletes:
    def test_bm25_delete_by_ids_and_file_name_persists(self, tmp_path):
        store = BM25Store(persist_dir=str(tmp_path))
        c1 = make_chunk("alpha unique document", file_path="a.md", file_name="a.md", chunk_index=0)
        c2 = make_chunk("beta unique document", file_path="b.md", file_name="b.md", chunk_index=0)
        c3 = make_chunk("gamma unique document", file_path="c.md", file_name="c.md", chunk_index=0)
        store.add_chunks([c1, c2, c3])

        assert store.delete_by_ids([c1.id]) == 1
        assert len(store.chunks) == 2

        assert store.delete_by_file_name("b.md") == 1
        assert len(store.chunks) == 1

        reloaded = BM25Store(persist_dir=str(tmp_path))
        assert len(reloaded.chunks) == 1
        assert reloaded.chunks[0]["id"] == c3.id

    def test_chroma_store_delete_methods_delegate_to_collection(self):
        store = VectorStore.__new__(VectorStore)
        store.collection = MagicMock()

        assert store.delete_by_ids([]) == 0
        store.collection.delete.assert_not_called()

        assert store.delete_by_ids(["id-1", "id-2"]) == 2
        store.collection.delete.assert_called_with(ids=["id-1", "id-2"])

        store.delete_by_file_name("docs/a.md")
        store.collection.delete.assert_called_with(where={"file_name": "docs/a.md"})


class TestIncrementalSyncDirectory:
    def test_sha256_changes_when_content_changes(self, tmp_path):
        p = tmp_path / "doc.md"
        p.write_text("v1", encoding="utf-8")
        h1 = compute_file_sha256(p)
        p.write_text("v2", encoding="utf-8")
        h2 = compute_file_sha256(p)
        assert h1 != h2
        assert len(h1) == 64

    def test_add_skip_modify_delete_lifecycle(self, tmp_path):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        storage_dir = tmp_path / "storage"
        manifest_path = storage_dir / "ingestion_manifest.json"

        (docs_dir / "a.md").write_text("Alpha service handles authentication tokens.", encoding="utf-8")
        (docs_dir / "b.md").write_text("Beta service handles billing invoices.", encoding="utf-8")

        pipeline = IngestionPipeline(chunk_size=500, chunk_overlap=50)
        vstore = FakeVectorStore()
        bm25 = BM25Store(persist_dir=str(storage_dir))

        # 1. Initial sync adds both files
        r1 = pipeline.sync_directory(str(docs_dir), vstore, bm25, manifest_path=manifest_path)
        assert r1.files_added == 2
        assert r1.files_unchanged == 0
        assert r1.files_modified == 0
        assert r1.files_deleted == 0
        assert r1.chunks_added == 2
        assert vstore.add_calls == 1
        assert len(bm25.chunks) == 2

        # 2. Second sync with no changes skips everything (no re-embedding!)
        r2 = pipeline.sync_directory(str(docs_dir), vstore, bm25, manifest_path=manifest_path)
        assert r2.files_added == 0
        assert r2.files_unchanged == 2
        assert r2.chunks_added == 0
        assert vstore.add_calls == 1

        # 3. Modify a.md -> old chunk deleted, new chunk upserted, b.md untouched
        (docs_dir / "a.md").write_text("Alpha service now uses OAuth2 JWT tokens.", encoding="utf-8")
        r3 = pipeline.sync_directory(str(docs_dir), vstore, bm25, manifest_path=manifest_path)
        assert r3.files_modified == 1
        assert r3.files_unchanged == 1
        assert r3.chunks_deleted == 1
        assert r3.chunks_added == 1
        assert vstore.add_calls == 2
        assert len(vstore.chunks_by_id) == 2
        assert len(bm25.chunks) == 2
        assert any("OAuth2" in c["content"] for c in bm25.chunks)
        assert not any("authentication tokens" in c["content"] for c in bm25.chunks)

        # 4. Delete b.md -> removed from both stores and manifest
        (docs_dir / "b.md").unlink()
        r4 = pipeline.sync_directory(str(docs_dir), vstore, bm25, manifest_path=manifest_path)
        assert r4.files_deleted == 1
        assert r4.files_unchanged == 1
        assert r4.chunks_deleted == 1
        assert r4.total_files_tracked == 1
        assert len(vstore.chunks_by_id) == 1
        assert len(bm25.chunks) == 1

        # 5. full_rebuild=True forces re-ingestion of unchanged files
        r5 = pipeline.sync_directory(str(docs_dir), vstore, bm25, manifest_path=manifest_path, full_rebuild=True)
        assert r5.files_modified == 1
        assert r5.files_unchanged == 0
        assert r5.chunks_added == 1
