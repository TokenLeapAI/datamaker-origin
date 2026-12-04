"""Appendix C stand-in: cosine similarity, Flesch–Kincaid reading level, TTR diversity."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from lib.io_utils import load_seed_jsonl

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENT_SPLIT_RE = re.compile(r"[.!?]+[\s\"')\]]*")


@dataclass(frozen=True)
class PairScore:
    source_id: str
    style: str
    synthetic_id: str
    cosine: float


@dataclass(frozen=True)
class DocMetrics:
    id: str
    group: str  # "real" or style name
    flesch_kincaid: float
    ttr: float
    n_words: int
    n_sentences: int
    n_types: int


@dataclass(frozen=True)
class GroupSummary:
    group: str
    n_docs: int
    mean_flesch_kincaid: float
    mean_ttr: float
    mean_cosine_vs_real: float | None
    n_pairs: int


@dataclass(frozen=True)
class AnalysisReport:
    embedding_model: str
    device: str
    remove_outliers: bool
    outlier_z: float
    n_real: int
    n_synthetic: int
    n_pairs: int
    mean_cosine_real_synthetic: float | None
    mean_cosine_real_real: float | None
    pairs: list[PairScore]
    per_doc: list[DocMetrics]
    per_group: list[GroupSummary]


def validate_synthetic_record(record: dict, *, line_no: int, path: Path) -> dict:
    for key in ("id", "style", "text", "source_id"):
        if key not in record:
            raise ValueError(f"Line {line_no} of {path}: record must include '{key}'")
    syn_id = record["id"]
    style = record["style"]
    text = record["text"]
    source_id = record["source_id"]
    if not isinstance(syn_id, str) or not syn_id.strip():
        raise ValueError(f"Line {line_no} of {path}: 'id' must be a non-empty string")
    if not isinstance(style, str) or not style.strip():
        raise ValueError(f"Line {line_no} of {path}: 'style' must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Line {line_no} of {path}: 'text' must be a non-empty string")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError(f"Line {line_no} of {path}: 'source_id' must be a non-empty string")
    cleaned = dict(record)
    cleaned["id"] = syn_id.strip()
    cleaned["style"] = style.strip()
    cleaned["text"] = text.strip()
    cleaned["source_id"] = source_id.strip()
    return cleaned


def load_synthetic_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Synthetic JSONL not found: {path}")
    records: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        line = line.strip("\r").strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected JSON object on line {line_no} of {path}")
        records.append(validate_synthetic_record(record, line_no=line_no, path=path))
    if not records:
        raise ValueError(f"No synthetic records found in {path}")
    return records


def _tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def _count_syllables(word: str) -> int:
    """Approximate English syllable count for Flesch–Kincaid."""
    w = word.lower()
    if not w:
        return 0
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for ch in w:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if w.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def _sentence_count(text: str) -> int:
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text) if p.strip()]
    return max(1, len(parts)) if text.strip() else 0


def flesch_kincaid_grade(text: str) -> float:
    """Flesch–Kincaid grade level (Appendix C reading-level metric)."""
    words = _tokenize(text)
    n_words = len(words)
    if n_words == 0:
        return 0.0
    n_sents = _sentence_count(text)
    n_syll = sum(_count_syllables(w) for w in words)
    return 0.39 * (n_words / n_sents) + 11.8 * (n_syll / n_words) - 15.59


def type_token_ratio(text: str) -> tuple[float, int, int]:
    """Return (TTR, n_types, n_tokens)."""
    tokens = _tokenize(text)
    n_tokens = len(tokens)
    if n_tokens == 0:
        return 0.0, 0, 0
    n_types = len(set(tokens))
    return n_types / n_tokens, n_types, n_tokens


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _filter_outliers(values: list[float], *, z: float) -> list[float]:
    if len(values) < 3:
        return list(values)
    mu = sum(values) / len(values)
    var = sum((v - mu) ** 2 for v in values) / len(values)
    sigma = math.sqrt(var)
    if sigma == 0.0:
        return list(values)
    return [v for v in values if abs(v - mu) <= z * sigma]


def resolve_device(device: str) -> str:
    choice = device.strip().lower()
    if choice == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if choice not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device '{device}' (use auto/cpu/cuda/mps)")
    if choice == "cuda" and not torch.cuda.is_available():
        raise ValueError("device=cuda requested but CUDA is unavailable")
    if choice == "mps" and not (
        getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    ):
        raise ValueError("device=mps requested but MPS is unavailable")
    return choice


def _embed_texts(
    texts: list[str],
    *,
    model_name: str,
    device: str,
    batch_size: int = 8,
) -> torch.Tensor:
    """SimCSE-style CLS embeddings, L2-normalized (paper: SimCSE BERT)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    vectors: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                outputs = model(**encoded)
                # SimCSE uses [CLS] (pooler_output when available, else hidden[:, 0])
                if getattr(outputs, "pooler_output", None) is not None:
                    cls = outputs.pooler_output
                else:
                    cls = outputs.last_hidden_state[:, 0]
                cls = torch.nn.functional.normalize(cls, p=2, dim=1)
                vectors.append(cls.cpu())
    finally:
        del model
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return torch.cat(vectors, dim=0)


def _cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ b.T


def compute_doc_metrics(doc_id: str, group: str, text: str) -> DocMetrics:
    fk = flesch_kincaid_grade(text)
    ttr, n_types, n_words = type_token_ratio(text)
    return DocMetrics(
        id=doc_id,
        group=group,
        flesch_kincaid=fk,
        ttr=ttr,
        n_words=n_words,
        n_sentences=_sentence_count(text),
        n_types=n_types,
    )


def run_analysis(
    real_docs: list[dict],
    synthetic: list[dict],
    *,
    embedding_model: str,
    device: str = "auto",
    remove_outliers: bool = True,
    outlier_z: float = 2.0,
) -> AnalysisReport:
    resolved = resolve_device(device)
    real_by_id = {r["id"]: r for r in real_docs}

    pairs_meta: list[tuple[str, str, str, str, str]] = []
    # (source_id, style, syn_id, real_text, syn_text)
    missing_sources: list[str] = []
    for syn in synthetic:
        source = real_by_id.get(syn["source_id"])
        if source is None:
            missing_sources.append(syn["source_id"])
            continue
        pairs_meta.append(
            (syn["source_id"], syn["style"], syn["id"], source["text"], syn["text"])
        )
    if missing_sources:
        unique_missing = sorted(set(missing_sources))
        raise ValueError(
            "Synthetic source_id(s) not found in real docs: " + ", ".join(unique_missing)
        )
    if not pairs_meta:
        raise ValueError("No real–synthetic pairs to analyze")

    # Embed unique texts once
    text_keys: list[str] = []
    text_values: list[str] = []
    key_to_idx: dict[str, int] = {}

    def _add_text(key: str, text: str) -> None:
        if key in key_to_idx:
            return
        key_to_idx[key] = len(text_keys)
        text_keys.append(key)
        text_values.append(text)

    for doc in real_docs:
        _add_text(f"real::{doc['id']}", doc["text"])
    for syn in synthetic:
        _add_text(f"syn::{syn['id']}", syn["text"])

    embeddings = _embed_texts(text_values, model_name=embedding_model, device=resolved)

    pair_scores: list[PairScore] = []
    cosine_values: list[float] = []
    for source_id, style, syn_id, _real_text, _syn_text in pairs_meta:
        i = key_to_idx[f"real::{source_id}"]
        j = key_to_idx[f"syn::{syn_id}"]
        score = float(_cosine_matrix(embeddings[i : i + 1], embeddings[j : j + 1])[0, 0])
        pair_scores.append(
            PairScore(source_id=source_id, style=style, synthetic_id=syn_id, cosine=score)
        )
        cosine_values.append(score)

    if remove_outliers and len(cosine_values) >= 3:
        mu = sum(cosine_values) / len(cosine_values)
        var = sum((v - mu) ** 2 for v in cosine_values) / len(cosine_values)
        sigma = math.sqrt(var)
        if sigma > 0.0:
            filtered_pairs = [
                p for p in pair_scores if abs(p.cosine - mu) <= outlier_z * sigma
            ]
            if filtered_pairs:
                pair_scores = filtered_pairs
                cosine_values = [p.cosine for p in pair_scores]

    # Real–real baseline: all unordered pairs of distinct real docs
    real_ids = [d["id"] for d in real_docs]
    real_real: list[float] = []
    for i, id_a in enumerate(real_ids):
        for id_b in real_ids[i + 1 :]:
            ia = key_to_idx[f"real::{id_a}"]
            ib = key_to_idx[f"real::{id_b}"]
            real_real.append(
                float(_cosine_matrix(embeddings[ia : ia + 1], embeddings[ib : ib + 1])[0, 0])
            )
    if remove_outliers and real_real:
        real_real = _filter_outliers(real_real, z=outlier_z)

    per_doc: list[DocMetrics] = []
    for doc in real_docs:
        per_doc.append(compute_doc_metrics(doc["id"], "real", doc["text"]))
    for syn in synthetic:
        per_doc.append(compute_doc_metrics(syn["id"], syn["style"], syn["text"]))

    groups = ["real"] + sorted({s["style"] for s in synthetic})
    per_group: list[GroupSummary] = []
    for group in groups:
        docs = [d for d in per_doc if d.group == group]
        fk_vals = [d.flesch_kincaid for d in docs]
        ttr_vals = [d.ttr for d in docs]
        if remove_outliers:
            fk_vals = _filter_outliers(fk_vals, z=outlier_z)
            ttr_vals = _filter_outliers(ttr_vals, z=outlier_z)
        if group == "real":
            mean_cos: float | None = None
            n_pairs = 0
        else:
            style_cos = [p.cosine for p in pair_scores if p.style == group]
            mean_cos = _mean(style_cos)
            n_pairs = len(style_cos)
        per_group.append(
            GroupSummary(
                group=group,
                n_docs=len(docs),
                mean_flesch_kincaid=_mean(fk_vals) if fk_vals else 0.0,
                mean_ttr=_mean(ttr_vals) if ttr_vals else 0.0,
                mean_cosine_vs_real=mean_cos,
                n_pairs=n_pairs,
            )
        )

    return AnalysisReport(
        embedding_model=embedding_model,
        device=resolved,
        remove_outliers=remove_outliers,
        outlier_z=outlier_z,
        n_real=len(real_docs),
        n_synthetic=len(synthetic),
        n_pairs=len(pair_scores),
        mean_cosine_real_synthetic=_mean(cosine_values),
        mean_cosine_real_real=_mean(real_real),
        pairs=pair_scores,
        per_doc=per_doc,
        per_group=per_group,
    )


def report_to_dict(report: AnalysisReport) -> dict[str, Any]:
    return {
        "embedding_model": report.embedding_model,
        "device": report.device,
        "remove_outliers": report.remove_outliers,
        "outlier_z": report.outlier_z,
        "n_real": report.n_real,
        "n_synthetic": report.n_synthetic,
        "n_pairs": report.n_pairs,
        "mean_cosine_real_synthetic": report.mean_cosine_real_synthetic,
        "mean_cosine_real_real": report.mean_cosine_real_real,
        "pairs": [
            {
                "source_id": p.source_id,
                "style": p.style,
                "synthetic_id": p.synthetic_id,
                "cosine": p.cosine,
            }
            for p in report.pairs
        ],
        "per_doc": [
            {
                "id": d.id,
                "group": d.group,
                "flesch_kincaid": d.flesch_kincaid,
                "ttr": d.ttr,
                "n_words": d.n_words,
                "n_sentences": d.n_sentences,
                "n_types": d.n_types,
            }
            for d in report.per_doc
        ],
        "per_group": [
            {
                "group": g.group,
                "n_docs": g.n_docs,
                "mean_flesch_kincaid": g.mean_flesch_kincaid,
                "mean_ttr": g.mean_ttr,
                "mean_cosine_vs_real": g.mean_cosine_vs_real,
                "n_pairs": g.n_pairs,
            }
            for g in report.per_group
        ],
    }


def load_real_docs(path: Path) -> list[dict]:
    return load_seed_jsonl(path)
