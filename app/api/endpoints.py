import json
import logging
import os
import time
from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.generation.generator import Generator
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.agentic import AgenticCRAGRetriever
from app.retrieval.retriever import Retriever
from app.vector_store.bm25_store import BM25Store
from app.vector_store.chroma_store import VectorStore

logger = logging.getLogger(__name__)

app = FastAPI(title="Production RAG System API", version="2.0.0")


# Lazily-constructed, process-wide singletons. Building a VectorStore loads the
# embedding model, so this must not happen at import time (it would make the
# module impossible to import in tests or CLI tooling without a model already
# downloaded, and would slow down app startup unnecessarily). FastAPI's
# dependency overrides also let tests swap these out entirely.
@lru_cache
def get_vector_store() -> VectorStore:
    return VectorStore()


@lru_cache
def get_bm25_store() -> BM25Store:
    return BM25Store()


@lru_cache
def get_retriever() -> Retriever:
    return Retriever(get_vector_store(), get_bm25_store())


@lru_cache
def get_generator() -> Generator:
    return Generator()


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=settings.retrieval_top_k, ge=1, le=50)
    agentic: bool = False

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=settings.retrieval_top_k, ge=1)
    model: str | None = settings.llm_model
    agentic: bool = False

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


class IngestRequest(BaseModel):
    directory: str = Field(min_length=1)
    incremental: bool = True
    full_rebuild: bool = False


def _run_retrieval(
    retriever: Retriever,
    query: str,
    *,
    top_k: int,
    agentic: bool,
) -> tuple[list[tuple[str, dict, float]], bool, dict, float]:
    t0 = time.perf_counter()
    if agentic:
        agentic_res = AgenticCRAGRetriever(retriever).retrieve(query, top_k=top_k)
        chunks = agentic_res.results
        abstain = agentic_res.abstain
        trace = agentic_res.to_trace_dict()
    else:
        chunks = retriever.retrieve(query, top_k=top_k)
        abstain = False
        raw_trace = getattr(retriever, "last_trace", None)
        trace = dict(raw_trace) if isinstance(raw_trace, dict) else {}
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return chunks, abstain, trace, latency_ms


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve_passages(req: RetrieveRequest, retriever: Annotated[Retriever, Depends(get_retriever)]):
    top_k = req.top_k or settings.retrieval_top_k
    chunks, abstain, trace, latency_ms = _run_retrieval(retriever, req.query, top_k=top_k, agentic=req.agentic)
    passages = [
        {
            "source_id": idx,
            "file_name": meta.get("file_name", "Unknown Source"),
            "chunk_index": meta.get("chunk_index"),
            "score": round(float(score), 4),
            "content": content,
            "metadata": meta,
        }
        for idx, (content, meta, score) in enumerate(chunks, start=1)
    ]
    logger.info(
        "POST /retrieve query_len=%d agentic=%s results=%d latency_ms=%.2f",
        len(req.query),
        req.agentic,
        len(passages),
        latency_ms,
    )
    return {
        "query": req.query,
        "passages": passages,
        "abstain": abstain,
        "latency_ms": latency_ms,
        "trace": trace,
    }


@app.post("/ask")
def ask_question(req: AskRequest, retriever: Annotated[Retriever, Depends(get_retriever)]):
    t_total = time.perf_counter()
    top_k = req.top_k or settings.retrieval_top_k
    chunks, _abstain, trace, ret_ms = _run_retrieval(retriever, req.query, top_k=top_k, agentic=req.agentic)
    if not chunks:
        return {"final_answer": "No relevant context found.", "retrieved_sources": []}

    t_gen = time.perf_counter()
    gen = Generator(model_name=req.model) if req.model else get_generator()
    answer = gen.generate_answer(req.query, chunks)
    gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

    answer["latency_ms"] = {"retrieval": ret_ms, "generation": gen_ms, "total": total_ms}
    answer["trace"] = trace
    logger.info(
        "POST /ask query_len=%d agentic=%s abstained=%s ret_ms=%.2f gen_ms=%.2f total_ms=%.2f",
        len(req.query),
        req.agentic,
        answer.get("abstained", False),
        ret_ms,
        gen_ms,
        total_ms,
    )
    return answer


@app.post("/ask/stream")
def ask_question_stream(req: AskRequest, retriever: Annotated[Retriever, Depends(get_retriever)]):
    """Stream grounded answers over Server-Sent Events (sources -> tokens -> done with verification)."""
    t_total = time.perf_counter()
    top_k = req.top_k or settings.retrieval_top_k
    chunks, _abstain, trace, ret_ms = _run_retrieval(retriever, req.query, top_k=top_k, agentic=req.agentic)
    gen = Generator(model_name=req.model) if req.model else get_generator()
    sources, token_iter, pre_abstained, abstention_reason = gen.stream_answer(req.query, chunks)

    def event_generator() -> Iterator[str]:
        yield f"event: sources\ndata: {json.dumps({'retrieved_sources': sources, 'retrieval_ms': ret_ms})}\n\n"
        collected: list[str] = []
        t_gen = time.perf_counter()
        try:
            for token in token_iter:
                collected.append(token)
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
        except Exception as exc:
            logger.error("Streaming generation error: %s", exc)
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

        full_answer = "".join(collected)
        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        verification_dict = None
        abstained = pre_abstained
        if not pre_abstained and gen.verify_citations and chunks:
            ver = gen.verifier.verify(full_answer, chunks)
            abstained = ver.abstained
            verification_dict = ver.to_dict()
        elif pre_abstained:
            verification_dict = {"abstained": True, "abstention_reason": abstention_reason}

        done_payload = {
            "abstained": abstained,
            "verification": verification_dict,
            "latency_ms": {"retrieval": ret_ms, "generation": gen_ms, "total": total_ms},
            "trace": trace,
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/ingest")
def ingest_directory(
    req: IngestRequest,
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    bm25_store: Annotated[BM25Store, Depends(get_bm25_store)],
):
    if not os.path.isdir(req.directory):
        raise HTTPException(status_code=400, detail=f"Directory not found: {req.directory}")

    pipeline = IngestionPipeline()
    persist_dir = getattr(bm25_store, "persist_dir", None)
    if req.incremental and isinstance(persist_dir, str):
        manifest_path = os.path.join(persist_dir, "ingestion_manifest.json")
        report = pipeline.sync_directory(
            req.directory,
            vector_store,
            bm25_store,
            manifest_path=manifest_path,
            full_rebuild=req.full_rebuild,
        )
        if report.chunks_added == 0 and report.total_files_tracked == 0:
            return {"status": "success", "chunks_indexed": 0, "message": "No documents found."}
        return {"status": "success", "chunks_indexed": report.chunks_added, "sync_report": report.to_dict()}

    chunks = pipeline.process_directory(req.directory)
    if chunks:
        vector_store.add_chunks(chunks)
        bm25_store.add_chunks(chunks)
        return {"status": "success", "chunks_indexed": len(chunks)}
    return {"status": "success", "chunks_indexed": 0, "message": "No documents found."}
