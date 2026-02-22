from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, Optional, TypeVar

import chromadb
from llama_index.core import (
    Document,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

T = TypeVar("T")

STORE_NAME_PREFIX = "docs_store.v"  # dirs like docs_store.v12


@dataclass(slots=True)
class ErrorInfo:
    message: str
    type: str = "Error"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Result(Generic[T]):
    ok: bool
    value: Optional[T] = None
    error: Optional[ErrorInfo] = None

    @staticmethod
    def success(value: T) -> "Result[T]":
        return Result(ok=True, value=value)

    @staticmethod
    def fail(message: str, *, type: str = "Error", **details: Any) -> "Result[T]":
        return Result(
            ok=False, error=ErrorInfo(message=message, type=type, details=details)
        )


@dataclass(slots=True)
class IngestionValue:
    index_id: str  # e.g. "chroma:<path>"
    document_count: int
    chunk_count: int = 0
    warnings: list[str] = field(default_factory=list)
    elapsed_ms: int = 0


class VersionResolvedEvent(Event):
    data_dir: str
    output_dir: str
    latest_version: Optional[int]


class LoadedEvent(Event):
    output_dir: str
    latest_version: Optional[int]
    documents: list[Document]


def parse_version_from_name(name: str) -> Optional[int]:
    # expected: "docs_store.v12"
    if not name.startswith(STORE_NAME_PREFIX):
        return None
    last = name.split(".")[-1]  # "v12"
    if not last.startswith("v"):
        return None
    digits = last[1:]
    return int(digits) if digits.isdigit() else None


def get_latest_version(output_dir: Path) -> Optional[int]:
    if not output_dir.is_dir():
        return None

    best: Optional[int] = None
    for entry in output_dir.iterdir():
        if not entry.is_dir():
            continue
        v = parse_version_from_name(entry.name)
        if v is None:
            continue
        best = v if best is None else max(best, v)
    return best


def version_dir(output_dir: Path, version: int) -> Path:
    return output_dir / f"{STORE_NAME_PREFIX}{version}"


class LocalVectorIngestionWorkflow(Workflow):
    @step
    async def resolve_version(
        self, ctx: Context, ev: StartEvent
    ) -> VersionResolvedEvent | StopEvent:
        data_dir = ev.get("data_dir")
        output_dir = ev.get("output_dir")

        if not data_dir: 
            return StopEvent(Result.fail("Missing `data_dir`"))

        if not output_dir:
            return StopEvent(Result.fail("Missing `output_dir`"))

        out = Path(output_dir)
        latest = get_latest_version(out)
        print(f"Current version: {latest}")

        await ctx.store.set("db.latest_version", latest)
        await ctx.store.set("db.output_dir", str(out))

        return VersionResolvedEvent(
            data_dir=str(data_dir),
            output_dir=str(out),
            latest_version=latest,
        )

    @step
    async def load_documents(self, ev: VersionResolvedEvent) -> LoadedEvent | None:
        documents = SimpleDirectoryReader(ev.data_dir).load_data()
        print(f"Loaded {len(documents)} documents")

        # TODO: smarter chunking, error messages, etc

        return LoadedEvent(
            output_dir=ev.output_dir,
            latest_version=ev.latest_version,
            documents=documents,
        )

    @step
    async def generate_store(self, ev: LoadedEvent) -> StopEvent:
        if not ev.documents:
            return StopEvent(
                result=Result.fail("No documents loaded", type="EmptyInput")
            )

        t0 = time.perf_counter()

        next_version = 1 if ev.latest_version is None else ev.latest_version + 1
        out = Path(ev.output_dir)
        db_path = version_dir(out, next_version)

        # Ensure the directory exists (Chroma will create files inside)
        db_path.mkdir(parents=True, exist_ok=True)

        embed_model = OllamaEmbedding(
            model_name="nomic-embed-text",
            base_url="http://localhost:11434",
        )

        db = chromadb.PersistentClient(path=str(db_path))
        collection = db.get_or_create_collection("my_docs")
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        # Build index ONCE, using the persistent vector store
        _ = VectorStoreIndex.from_documents(
            ev.documents,
            storage_context=storage_context,
            embed_model=embed_model,
        )

        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        value = IngestionValue(
            index_id=f"chroma:{db_path}",
            document_count=len(ev.documents),
            elapsed_ms=elapsed_ms,
        )

        # Return either `value` or the `index`.
        # For ingestion, returning the value is often cleaner.
        return StopEvent(result=Result.success(value))
