"""Build Ski mode records from questions / QA / contexts."""

from __future__ import annotations

from typing import Any, Iterable

# Modes that need question-only synthesis.
QUESTION_MODES = frozenset({"q", "qc", "qc-asm"})
# Modes that need interleaved QA synthesis.
QA_MODES = frozenset({"qa", "qa-asm", "qca", "qca-asm"})
ALL_MODES = frozenset({"q", "qc", "qc-asm", "qa", "qa-asm", "qca", "qca-asm"})
PAIR_MODES = frozenset({"q", "qc", "qa", "qca", "qa-asm", "qca-asm"})
ARTICLE_MODES = frozenset({"qc-asm"})


def needs_question_synthesis(modes: Iterable[str]) -> bool:
    return bool(QUESTION_MODES.intersection(modes))


def needs_qa_synthesis(modes: Iterable[str]) -> bool:
    return bool(QA_MODES.intersection(modes))


def zip_questions_contexts(
    questions: list[str],
    windows: list[str],
) -> list[tuple[str, str]]:
    count = min(len(questions), len(windows))
    return list(zip(questions[:count], windows[:count]))


def zip_qa_contexts(
    pairs: list[dict[str, str]],
    windows: list[str],
) -> list[tuple[str, str, str]]:
    count = min(len(pairs), len(windows))
    out: list[tuple[str, str, str]] = []
    for i in range(count):
        out.append((pairs[i]["q"], windows[i], pairs[i]["a"]))
    return out


def build_pair_records(
    *,
    doc_id: str,
    mode: str,
    ngram: int,
    questions: list[str],
    windows: list[str],
    answers: list[str] | None = None,
    model: str | None = None,
    generated_at: str | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if mode in {"q", "qc"}:
        pairs = zip_questions_contexts(questions, windows)
        for idx, (question, context) in enumerate(pairs):
            record: dict[str, Any] = {
                "id": f"{doc_id}:{mode}:n{ngram}:{idx}",
                "doc_id": doc_id,
                "mode": mode,
                "ngram": ngram,
                "question": question,
                "index": idx,
            }
            if mode == "qc":
                record["context"] = context
            _attach_extra(record, model=model, generated_at=generated_at, windows=windows)
            records.append(record)
        return records

    if mode in {"qa", "qca", "qa-asm", "qca-asm"}:
        if answers is None:
            return []
        count = min(len(questions), len(windows), len(answers))
        for idx in range(count):
            record = {
                "id": f"{doc_id}:{mode}:n{ngram}:{idx}",
                "doc_id": doc_id,
                "mode": mode,
                "ngram": ngram,
                "question": questions[idx],
                "answer": answers[idx],
                "index": idx,
            }
            if mode in {"qca", "qca-asm"}:
                record["context"] = windows[idx]
            _attach_extra(record, model=model, generated_at=generated_at, windows=windows)
            records.append(record)
        return records

    raise ValueError(f"Unsupported pair mode: {mode}")


def build_qc_asm_article(
    *,
    doc_id: str,
    ngrams: list[int],
    question_context_pairs: list[tuple[str, str]],
    model: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any] | None:
    """Join all QC pairs into one assembled article (upstream QCASM style)."""
    if not question_context_pairs:
        return None
    text = " ".join(f"{question} {context}" for question, context in question_context_pairs)
    record: dict[str, Any] = {
        "id": f"{doc_id}:qc-asm",
        "doc_id": doc_id,
        "mode": "qc-asm",
        "ngrams": list(ngrams),
        "text": text,
        "pair_count": len(question_context_pairs),
    }
    _attach_extra(record, model=model, generated_at=generated_at, windows=None)
    return record


def _attach_extra(
    record: dict[str, Any],
    *,
    model: str | None,
    generated_at: str | None,
    windows: list[str] | None,
) -> None:
    if model is not None:
        record["model"] = model
    if generated_at is not None:
        record["generated_at"] = generated_at
    if windows is not None:
        record["windows"] = list(windows)
