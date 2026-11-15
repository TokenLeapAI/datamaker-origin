"""Corpus retrieval: TF-IDF stand-in or dense GTE+FAISS with modified MMR."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _tf(tokens: list[str]) -> dict[str, float]:
    counts = Counter(tokens)
    if not counts:
        return {}
    total = float(sum(counts.values()))
    return {term: count / total for term, count in counts.items()}


def cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    shared = 0.0
    for term, weight in a.items():
        if term in b:
            shared += weight * b[term]
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return shared / (norm_a * norm_b)


def cosine_dense(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


class CorpusIndex(Protocol):
    documents: list[dict]

    def by_id(self, doc_id: str) -> dict | None: ...


@dataclass
class TfidfCorpusIndex:
    documents: list[dict]
    idf: dict[str, float]
    vectors: dict[str, dict[str, float]]
    backend: str = "tfidf"

    @classmethod
    def build(cls, documents: list[dict]) -> TfidfCorpusIndex:
        tokenized = {doc["id"]: tokenize(doc["contents"]) for doc in documents}
        df: Counter[str] = Counter()
        for tokens in tokenized.values():
            df.update(set(tokens))
        n_docs = max(len(documents), 1)
        idf = {
            term: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0
            for term, count in df.items()
        }
        vectors: dict[str, dict[str, float]] = {}
        for doc in documents:
            tf = _tf(tokenized[doc["id"]])
            vectors[doc["id"]] = {
                term: weight * idf.get(term, 0.0) for term, weight in tf.items()
            }
        return cls(documents=list(documents), idf=idf, vectors=vectors)

    def encode(self, text: str) -> dict[str, float]:
        tf = _tf(tokenize(text))
        return {term: weight * self.idf.get(term, 0.0) for term, weight in tf.items()}

    def by_id(self, doc_id: str) -> dict | None:
        for doc in self.documents:
            if doc["id"] == doc_id:
                return doc
        return None


@dataclass
class DenseCorpusIndex:
    documents: list[dict]
    id_to_doc: dict[str, dict]
    id_to_row: dict[str, int]
    row_ids: list[str]
    faiss_index: Any
    encoder: Any
    embeddings: np.ndarray | None
    max_chars: int
    backend: str = "dense"

    @classmethod
    def load(
        cls,
        documents: list[dict],
        *,
        faiss_index_path: Path,
        faiss_ids_path: Path,
        embeddings_path: Path | None,
        embedding_model: str,
        device: str,
        max_chars: int,
    ) -> DenseCorpusIndex:
        import faiss
        from sentence_transformers import SentenceTransformer

        if not faiss_index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {faiss_index_path}")
        if not faiss_ids_path.exists():
            raise FileNotFoundError(f"FAISS id map not found: {faiss_ids_path}")

        row_ids: list[str] = []
        with faiss_ids_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                doc_id = record.get("id")
                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise ValueError(f"Invalid id on line {line_no} of {faiss_ids_path}")
                row_ids.append(doc_id.strip())

        index = faiss.read_index(str(faiss_index_path))
        if index.ntotal != len(row_ids):
            raise ValueError(
                f"FAISS ntotal={index.ntotal} != id map size={len(row_ids)}"
            )

        id_to_doc = {doc["id"]: doc for doc in documents}
        missing = [doc_id for doc_id in row_ids if doc_id not in id_to_doc]
        if missing:
            raise ValueError(
                f"{len(missing)} FAISS ids missing from corpus "
                f"(e.g. {missing[:3]})"
            )
        extra = len(id_to_doc) - len(row_ids)
        if extra > 0:
            logger.warning(
                "Corpus has %d docs not in FAISS id map; retrieval uses indexed docs only",
                extra,
            )

        ordered_docs = [id_to_doc[doc_id] for doc_id in row_ids]
        id_to_row = {doc_id: i for i, doc_id in enumerate(row_ids)}

        resolved = _resolve_device(device)
        logger.info(
            "Loading dense encoder %s on %s (index n=%d dim=%d)",
            embedding_model,
            resolved,
            index.ntotal,
            index.d,
        )
        encoder = SentenceTransformer(
            embedding_model, trust_remote_code=True, device=resolved
        )

        embeddings = None
        candidate_emb = embeddings_path
        if candidate_emb is None:
            candidate_emb = faiss_index_path.with_suffix(".npy")
        if candidate_emb.exists():
            embeddings = np.load(str(candidate_emb)).astype(np.float32)
            if embeddings.shape[0] != index.ntotal:
                raise ValueError(
                    f"Embeddings rows={embeddings.shape[0]} != FAISS ntotal={index.ntotal}"
                )
            logger.info("Loaded dense embeddings matrix %s", embeddings.shape)
        else:
            logger.warning(
                "No embeddings .npy at %s; MMR will reconstruct/re-encode vectors",
                candidate_emb,
            )

        return cls(
            documents=ordered_docs,
            id_to_doc=id_to_doc,
            id_to_row=id_to_row,
            row_ids=row_ids,
            faiss_index=index,
            encoder=encoder,
            embeddings=embeddings,
            max_chars=max_chars,
        )

    def by_id(self, doc_id: str) -> dict | None:
        return self.id_to_doc.get(doc_id)

    def encode_text(self, text: str) -> np.ndarray:
        clipped = text[: self.max_chars]
        vec = self.encoder.encode(
            [clipped],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vec[0], dtype=np.float32)

    def vector_for_id(self, doc_id: str) -> np.ndarray:
        row = self.id_to_row[doc_id]
        if self.embeddings is not None:
            return self.embeddings[row]
        if hasattr(self.faiss_index, "reconstruct"):
            return np.asarray(self.faiss_index.reconstruct(row), dtype=np.float32)
        return self.encode_text(self.id_to_doc[doc_id]["contents"])


def _resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return name


def _normalize_lambdas(
    lambda1: float, lambda2: float, lambda3: float
) -> tuple[float, float, float]:
    total = lambda1 + lambda2 + lambda3
    if total <= 0:
        return 1.0, 0.0, 0.0
    return lambda1 / total, lambda2 / total, lambda3 / total


def lexical_rerank_score(query: str, doc_text: str, source_text: str) -> float:
    """Higher when doc matches query but differs from source (complementarity)."""
    q = set(tokenize(query))
    d = set(tokenize(doc_text))
    s = set(tokenize(source_text))
    if not q or not d:
        return 0.0
    relevance = len(q & d) / float(len(q))
    overlap_source = len(d & s) / float(len(d))
    return relevance - 0.5 * overlap_source


def build_corpus_index(documents: list[dict], config: Any) -> Any:
    backend = getattr(config, "retrieval_backend", "tfidf")
    if backend == "tfidf":
        logger.info("Building TF-IDF corpus index (%d docs)", len(documents))
        return TfidfCorpusIndex.build(documents)
    if backend == "dense":
        emb_path = getattr(config, "faiss_embeddings", None)
        if emb_path is not None and str(emb_path) in {"", "none", "null"}:
            emb_path = None
        return DenseCorpusIndex.load(
            documents,
            faiss_index_path=config.faiss_index,
            faiss_ids_path=config.faiss_ids,
            embeddings_path=emb_path,
            embedding_model=config.embedding_model,
            device=config.encode_device,
            max_chars=config.encode_max_chars,
        )
    raise ValueError(f"Unknown retrieval_backend: {backend}")


def retrieve(
    index: Any,
    *,
    query: str,
    source_text: str,
    exclude_id: str | None,
    top_k: int,
    candidate_multiplier: int,
    retriever_type: str,
    lambda1: float,
    lambda2: float,
    lambda3: float,
) -> list[dict]:
    """Return up to top_k documents using standard / diverse MMR / lexical rerank."""
    backend = getattr(index, "backend", "tfidf")
    if backend == "dense":
        return _retrieve_dense(
            index,
            query=query,
            source_text=source_text,
            exclude_id=exclude_id,
            top_k=top_k,
            candidate_multiplier=candidate_multiplier,
            retriever_type=retriever_type,
            lambda1=lambda1,
            lambda2=lambda2,
            lambda3=lambda3,
        )
    return _retrieve_tfidf(
        index,
        query=query,
        source_text=source_text,
        exclude_id=exclude_id,
        top_k=top_k,
        candidate_multiplier=candidate_multiplier,
        retriever_type=retriever_type,
        lambda1=lambda1,
        lambda2=lambda2,
        lambda3=lambda3,
    )


def _retrieve_tfidf(
    index: TfidfCorpusIndex,
    *,
    query: str,
    source_text: str,
    exclude_id: str | None,
    top_k: int,
    candidate_multiplier: int,
    retriever_type: str,
    lambda1: float,
    lambda2: float,
    lambda3: float,
) -> list[dict]:
    l1, l2, l3 = _normalize_lambdas(lambda1, lambda2, lambda3)
    query_vec = index.encode(query)
    source_vec = index.encode(source_text)

    scored: list[tuple[float, dict]] = []
    for doc in index.documents:
        if exclude_id is not None and doc["id"] == exclude_id:
            continue
        rel = cosine_sparse(query_vec, index.vectors[doc["id"]])
        scored.append((rel, doc))
    scored.sort(key=lambda row: row[0], reverse=True)

    if retriever_type == "standard":
        return [doc for _, doc in scored[:top_k]]

    pool_size = max(top_k * candidate_multiplier, top_k)
    pool = [doc for _, doc in scored[:pool_size]]
    if not pool:
        return []

    selected: list[dict] = []
    remaining = list(pool)
    while remaining and len(selected) < top_k:
        best_doc = None
        best_score = float("-inf")
        for doc in remaining:
            rel = cosine_sparse(query_vec, index.vectors[doc["id"]])
            src_sim = cosine_sparse(index.vectors[doc["id"]], source_vec)
            if selected:
                div = max(
                    cosine_sparse(index.vectors[doc["id"]], index.vectors[other["id"]])
                    for other in selected
                )
            else:
                div = 0.0
            score = l1 * rel - l2 * src_sim - l3 * div
            if score > best_score:
                best_score = score
                best_doc = doc
        if best_doc is None:
            break
        selected.append(best_doc)
        remaining = [doc for doc in remaining if doc["id"] != best_doc["id"]]

    if retriever_type != "rerank":
        return selected

    reranked = sorted(
        selected,
        key=lambda doc: lexical_rerank_score(query, doc["contents"], source_text),
        reverse=True,
    )
    return reranked[:top_k]


def _retrieve_dense(
    index: DenseCorpusIndex,
    *,
    query: str,
    source_text: str,
    exclude_id: str | None,
    top_k: int,
    candidate_multiplier: int,
    retriever_type: str,
    lambda1: float,
    lambda2: float,
    lambda3: float,
) -> list[dict]:
    l1, l2, l3 = _normalize_lambdas(lambda1, lambda2, lambda3)
    query_vec = index.encode_text(query)
    source_vec = index.encode_text(source_text)

    pool_size = max(top_k * candidate_multiplier, top_k)
    search_k = min(max(pool_size * 5, pool_size + 10), index.faiss_index.ntotal)
    scores, rows = index.faiss_index.search(query_vec.reshape(1, -1), search_k)
    scored: list[tuple[float, dict]] = []
    for score, row in zip(scores[0].tolist(), rows[0].tolist()):
        if row < 0:
            continue
        doc_id = index.row_ids[row]
        if exclude_id is not None and doc_id == exclude_id:
            continue
        scored.append((float(score), index.id_to_doc[doc_id]))
        if len(scored) >= pool_size:
            break

    if retriever_type == "standard":
        return [doc for _, doc in scored[:top_k]]

    pool = [doc for _, doc in scored]
    if not pool:
        return []

    selected: list[dict] = []
    remaining = list(pool)
    while remaining and len(selected) < top_k:
        best_doc = None
        best_score = float("-inf")
        for doc in remaining:
            doc_vec = index.vector_for_id(doc["id"])
            rel = cosine_dense(query_vec, doc_vec)
            src_sim = cosine_dense(doc_vec, source_vec)
            if selected:
                div = max(
                    cosine_dense(doc_vec, index.vector_for_id(other["id"]))
                    for other in selected
                )
            else:
                div = 0.0
            score = l1 * rel - l2 * src_sim - l3 * div
            if score > best_score:
                best_score = score
                best_doc = doc
        if best_doc is None:
            break
        selected.append(best_doc)
        remaining = [doc for doc in remaining if doc["id"] != best_doc["id"]]

    if retriever_type != "rerank":
        return selected

    reranked = sorted(
        selected,
        key=lambda doc: lexical_rerank_score(query, doc["contents"], source_text),
        reverse=True,
    )
    return reranked[:top_k]
