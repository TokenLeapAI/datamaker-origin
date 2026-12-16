#!/usr/bin/env python3
"""Embed a HopWeaver corpus JSONL with GTE and write a FAISS IndexFlatIP + id map."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Avoid OpenMP/runtime clashes between torch and faiss on macOS.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from tqdm import tqdm


def load_corpus(path: Path) -> list[dict]:
    docs: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            for key in ("id", "title", "contents"):
                if key not in record or not str(record[key]).strip():
                    raise ValueError(f"Line {line_no}: missing/invalid '{key}'")
            docs.append(
                {
                    "id": str(record["id"]).strip(),
                    "title": str(record["title"]).strip(),
                    "contents": str(record["contents"]).strip(),
                }
            )
    if not docs:
        raise ValueError(f"No documents in {path}")
    return docs


def resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-index", type=Path, required=True)
    parser.add_argument("--output-ids", type=Path, required=True)
    parser.add_argument(
        "--output-embeddings",
        type=Path,
        default=None,
        help="Optional .npy of L2-normalized embeddings (speeds MMR)",
    )
    parser.add_argument(
        "--embedding-model",
        default="Alibaba-NLP/gte-multilingual-base",
        help="Sentence-Transformers / HF model id",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=4096)
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
    )
    args = parser.parse_args()

    docs = load_corpus(args.corpus)
    device = resolve_device(args.device)
    print(
        f"Loaded {len(docs)} docs; embedding on {device} with {args.embedding_model}",
        flush=True,
    )

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        args.embedding_model, trust_remote_code=True, device=device
    )
    # Probe dimension with one encode, then stream into a memmap to bound RAM.
    probe = model.encode(
        [docs[0]["contents"][: args.max_chars]],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    dim = int(np.asarray(probe).shape[-1])
    emb_path = args.output_embeddings
    if emb_path is None:
        emb_path = args.output_index.with_suffix(".npy")
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(
        str(emb_path), mode="w+", dtype=np.float32, shape=(len(docs), dim)
    )
    print(f"Embedding matrix {matrix.shape} -> {emb_path}", flush=True)

    for start in tqdm(range(0, len(docs), args.batch_size), desc="Embedding"):
        batch_docs = docs[start : start + args.batch_size]
        batch = [doc["contents"][: args.max_chars] for doc in batch_docs]
        emb = model.encode(
            batch,
            batch_size=len(batch),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        matrix[start : start + len(batch)] = np.asarray(emb, dtype=np.float32)
        if start % (args.batch_size * 20) == 0:
            matrix.flush()
    matrix.flush()

    # Import faiss only after torch/ST finished loading (prevents macOS segfaults).
    import faiss

    index = faiss.IndexFlatIP(dim)
    # Add in chunks to avoid a giant contiguous copy.
    add_bs = max(args.batch_size * 8, 1024)
    for start in tqdm(range(0, len(docs), add_bs), desc="FAISS add"):
        index.add(np.asarray(matrix[start : start + add_bs], dtype=np.float32))

    args.output_index.parent.mkdir(parents=True, exist_ok=True)
    args.output_ids.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.output_index))
    with args.output_ids.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps({"id": doc["id"]}, ensure_ascii=False) + "\n")

    print(
        f"Wrote FAISS index n={index.ntotal} dim={dim} -> {args.output_index}; "
        f"ids -> {args.output_ids}; embeddings -> {emb_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
