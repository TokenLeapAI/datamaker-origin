"""Document chunking: whitespace windows or embedding SemanticChunker."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, Protocol


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    text: str
    source_doc_id: str


class EmbeddingsClient(Protocol):
    def embed_documents(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]: ...

    def embed_query(
        self,
        text: str,
        *,
        model: str | None = None,
    ) -> list[float]: ...


def whitespace_tokens(text: str) -> list[str]:
    return text.split()


def chunk_documents(
    documents: list[dict],
    *,
    chunk_size: int,
) -> list[Chunk]:
    """Split each document into contiguous whitespace-token windows of ``chunk_size``.

    Windows do not overlap. Documents shorter than ``chunk_size`` yield a single chunk.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    chunks: list[Chunk] = []
    for doc in documents:
        doc_id = str(doc["id"])
        tokens = whitespace_tokens(str(doc["text"]))
        if not tokens:
            continue
        for start in range(0, len(tokens), chunk_size):
            window = tokens[start : start + chunk_size]
            text = " ".join(window).strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    text=text,
                    source_doc_id=doc_id,
                )
            )
    return chunks


class _OpenAILangchainEmbeddings:
    """Duck-typed LangChain Embeddings adapter over an OpenAI-compatible client."""

    def __init__(self, client: EmbeddingsClient, model: str):
        self._client = client
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts, model=self._model)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text, model=self._model)


def semantic_chunk_documents(
    documents: list[dict],
    *,
    chunk_size: int,
    embedding_model: str,
    embeddings_client: EmbeddingsClient,
) -> list[Chunk]:
    """Split docs with LangChain SemanticChunker via OpenAI-compatible embeddings.

    Matches gorilla ``raft.py``: ``number_of_chunks = ceil(len(text) / chunk_size)``
    using character length — not a hard token window.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not embedding_model.strip():
        raise ValueError("embedding_model must be a non-empty string")

    try:
        from langchain_experimental.text_splitter import SemanticChunker
    except ImportError as exc:
        raise RuntimeError(
            "chunker=semantic requires langchain-experimental; "
            "install with: pip install -r requirements.txt"
        ) from exc

    embeddings: Any = _OpenAILangchainEmbeddings(embeddings_client, embedding_model)
    chunks: list[Chunk] = []
    for doc in documents:
        doc_id = str(doc["id"])
        text = str(doc["text"]).strip()
        if not text:
            continue
        num_chunks = max(1, ceil(len(text) / chunk_size))
        splitter = SemanticChunker(embeddings, number_of_chunks=num_chunks)
        docs = splitter.create_documents([text])
        for piece in docs:
            content = str(piece.page_content).strip()
            if not content:
                continue
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    text=content,
                    source_doc_id=doc_id,
                )
            )
    return chunks
