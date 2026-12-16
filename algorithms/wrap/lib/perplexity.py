"""Teacher-forced perplexity over a Pile-like validation JSONL."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class DocScore:
    id: str
    domain: str
    nll_sum: float
    n_tokens: int
    perplexity: float


@dataclass(frozen=True)
class DomainScore:
    domain: str
    nll_sum: float
    n_tokens: int
    perplexity: float
    n_docs: int


@dataclass(frozen=True)
class PerplexityReport:
    model_name: str
    max_length: int
    stride: int
    device: str
    n_docs: int
    n_tokens: int
    nll_sum: float
    perplexity: float
    per_doc: list[DocScore]
    per_domain: list[DomainScore]


def validate_pile_val_record(record: dict, *, line_no: int, path: Path) -> dict:
    for key in ("id", "domain", "text"):
        if key not in record:
            raise ValueError(f"Line {line_no} of {path}: record must include '{key}'")
    doc_id = record["id"]
    domain = record["domain"]
    text = record["text"]
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"Line {line_no} of {path}: 'id' must be a non-empty string")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError(f"Line {line_no} of {path}: 'domain' must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Line {line_no} of {path}: 'text' must be a non-empty string")
    cleaned = dict(record)
    cleaned["id"] = doc_id.strip()
    cleaned["domain"] = domain.strip()
    cleaned["text"] = text.strip()
    return cleaned


def load_pile_val_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Pile val JSONL not found: {path}")
    records: list[dict] = []
    seen_ids: set[str] = set()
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
        record = validate_pile_val_record(record, line_no=line_no, path=path)
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No pile val records found in {path}")
    return records


def resolve_device(device: str) -> torch.device:
    name = device.strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def sliding_window_nll(
    model: Any,
    input_ids: torch.Tensor,
    *,
    max_length: int,
    stride: int,
) -> tuple[float, int]:
    """Return (sum NLL over scored tokens, scored token count) with HF-style stride."""
    if input_ids.dim() != 1:
        raise ValueError("input_ids must be 1-D")
    seq_len = int(input_ids.size(0))
    if seq_len < 2:
        return 0.0, 0

    nll_sum = 0.0
    n_tokens = 0
    device = next(model.parameters()).device

    for start in range(0, seq_len, stride):
        end = min(start + max_length, seq_len)
        chunk = input_ids[start:end].unsqueeze(0).to(device)
        # Tokens already scored in a previous window (except first window).
        trg_len = end - start if start == 0 else end - start - (max_length - stride)
        if trg_len <= 0:
            break

        with torch.no_grad():
            outputs = model(chunk, labels=chunk)
            # HF causal LM loss is mean NLL over non-ignored labels (shift inside).
            # Rebuild token NLLs so we only count the trailing trg_len predictions.
            logits = outputs.logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = chunk[:, 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            token_nll = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            # Align: predictions for positions 1..L-1; keep the last trg_len of those.
            keep = token_nll[-trg_len:] if trg_len <= token_nll.numel() else token_nll
            nll_sum += float(keep.sum().item())
            n_tokens += int(keep.numel())

        if end >= seq_len:
            break

    return nll_sum, n_tokens


def score_document(
    model: Any,
    tokenizer: Any,
    record: dict,
    *,
    max_length: int,
    stride: int,
) -> DocScore:
    encoded = tokenizer(
        record["text"],
        add_special_tokens=True,
        return_tensors="pt",
        truncation=False,
    )
    input_ids = encoded["input_ids"].squeeze(0)
    nll_sum, n_tokens = sliding_window_nll(
        model,
        input_ids,
        max_length=max_length,
        stride=stride,
    )
    ppl = math.exp(nll_sum / n_tokens) if n_tokens > 0 else float("inf")
    return DocScore(
        id=record["id"],
        domain=record["domain"],
        nll_sum=nll_sum,
        n_tokens=n_tokens,
        perplexity=ppl,
    )


def aggregate_domains(doc_scores: list[DocScore]) -> list[DomainScore]:
    buckets: dict[str, list[DocScore]] = {}
    for score in doc_scores:
        buckets.setdefault(score.domain, []).append(score)
    out: list[DomainScore] = []
    for domain in sorted(buckets):
        docs = buckets[domain]
        nll_sum = sum(d.nll_sum for d in docs)
        n_tokens = sum(d.n_tokens for d in docs)
        ppl = math.exp(nll_sum / n_tokens) if n_tokens > 0 else float("inf")
        out.append(
            DomainScore(
                domain=domain,
                nll_sum=nll_sum,
                n_tokens=n_tokens,
                perplexity=ppl,
                n_docs=len(docs),
            )
        )
    return out


def compute_perplexity(
    records: list[dict],
    *,
    model_name: str,
    max_length: int,
    stride: int,
    device: str,
) -> PerplexityReport:
    if max_length < 2:
        raise ValueError("max_length must be >= 2")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if stride > max_length:
        raise ValueError("stride cannot exceed max_length")

    torch_device = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(torch_device)
    model.eval()

    doc_scores = [
        score_document(
            model,
            tokenizer,
            record,
            max_length=max_length,
            stride=stride,
        )
        for record in records
    ]
    domain_scores = aggregate_domains(doc_scores)
    nll_sum = sum(d.nll_sum for d in doc_scores)
    n_tokens = sum(d.n_tokens for d in doc_scores)
    overall = math.exp(nll_sum / n_tokens) if n_tokens > 0 else float("inf")

    return PerplexityReport(
        model_name=model_name,
        max_length=max_length,
        stride=stride,
        device=str(torch_device),
        n_docs=len(doc_scores),
        n_tokens=n_tokens,
        nll_sum=nll_sum,
        perplexity=overall,
        per_doc=doc_scores,
        per_domain=domain_scores,
    )


def report_to_dict(report: PerplexityReport) -> dict[str, Any]:
    return {
        "model_name": report.model_name,
        "max_length": report.max_length,
        "stride": report.stride,
        "device": report.device,
        "n_docs": report.n_docs,
        "n_tokens": report.n_tokens,
        "nll_sum": report.nll_sum,
        "perplexity": report.perplexity,
        "per_domain": [
            {
                "domain": d.domain,
                "n_docs": d.n_docs,
                "n_tokens": d.n_tokens,
                "nll_sum": d.nll_sum,
                "perplexity": d.perplexity,
            }
            for d in report.per_domain
        ],
        "per_doc": [
            {
                "id": d.id,
                "domain": d.domain,
                "n_tokens": d.n_tokens,
                "nll_sum": d.nll_sum,
                "perplexity": d.perplexity,
            }
            for d in report.per_doc
        ],
    }
