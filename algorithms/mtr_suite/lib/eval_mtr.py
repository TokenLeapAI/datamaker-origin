"""MTR-EVAL: four-metric LLM-as-a-Judge ensemble for conversational retrieval samples."""

from __future__ import annotations

import logging
import random
import re
from typing import Any, Callable

from lib.io_utils import fill_prompt_template

logger = logging.getLogger(__name__)

ChatFn = Callable[..., str]

METRIC_KEYS = (
    "query_evidence_alignment",
    "evidence_completeness",
    "answer_faithfulness",
    "answer_quality",
)

# Paper tables present Completeness alongside 1–5 Likert metrics; upstream tag_score
# is 0/1 discriminability accuracy, so we also report mean*5 as a paper-comparable scale.
COMPLETENESS_SCALE = 5.0

_DOC_TAG_RE = re.compile(r"\[\d+\]")
_RATING_EXPLICIT_RE = re.compile(r"(?i)(?:\*\*Rating\*\*|Rating)\s*:?\s*([1-5])")
_STANDALONE_DIGIT_RE = re.compile(r"\b([1-5])\b")
_DOC_ID_RE = re.compile(r"\[(\d+)\]")
_DOC_ID_AT_END_RE = re.compile(r"\[(\d+)\]\s*$")
_DOC_ID_LABEL_RE = re.compile(
    r"(?i)(?:\*\*Document ID\*\*|Document ID)\s*:?\s*\[?(\d+)\]?"
)
_DOC_MOST_PROBABLE_RE = re.compile(
    r"(?i)Document\s*\[(\d+)\][^\n]{0,80}(?:most probable|most relevant|correct|best)"
)
_DOC_BRACKET_LEAD_RE = re.compile(r"(?i)^\s*\**\s*Document\s*\[(\d+)\]")


def strip_doc_tags(text: str) -> str:
    return _DOC_TAG_RE.sub("", text or "").strip()


def extract_turn_qa(sample: dict) -> tuple[str, str]:
    """Return (query, response) for the sample's current turn (last user/assistant)."""
    messages = sample.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Sample {sample.get('sample_id')!r} missing messages")
    query = None
    response = None
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if response is None and role == "assistant":
            response = content.strip()
        elif query is None and role == "user":
            query = content.strip()
        if query is not None and response is not None:
            break
    if query is None or response is None:
        raise ValueError(
            f"Sample {sample.get('sample_id')!r} needs a user query and assistant response"
        )
    return query, response


def parse_likert_1_5(text: str) -> int | None:
    """Extract a 1–5 rating; prefer explicit ``Rating: N``, else last standalone digit."""
    if not text or not str(text).strip():
        return None
    explicit = _RATING_EXPLICIT_RE.findall(text)
    if explicit:
        return int(explicit[-1])
    standalone = _STANDALONE_DIGIT_RE.findall(text)
    if standalone:
        return int(standalone[-1])
    return None


def parse_document_id(text: str) -> int | None:
    """Extract selected document id from Discriminability judge output.

    Prefer explicit ``Document ID: [N]``, then ``[N]`` at end of text (upstream),
    then phrasing like ``Document [N] is the most probable…``. Avoid taking the
    last incidental ``[N]`` from contrastive mentions of other docs.
    """
    if not text or not str(text).strip():
        return None
    cleaned = str(text).strip()
    labeled = _DOC_ID_LABEL_RE.findall(cleaned)
    if labeled:
        return int(labeled[-1])
    end_match = _DOC_ID_AT_END_RE.search(cleaned)
    if end_match:
        return int(end_match.group(1))
    probable = _DOC_MOST_PROBABLE_RE.findall(cleaned)
    if probable:
        return int(probable[0])
    for line in cleaned.splitlines():
        lead = _DOC_BRACKET_LEAD_RE.match(line.strip())
        if lead:
            return int(lead.group(1))
    # Last resort: first tagged id in the response (selection usually comes first).
    tagged = _DOC_ID_RE.findall(cleaned)
    if tagged:
        return int(tagged[0])
    return None


def build_query_evidence_prompt(template: str, *, document: str, question: str) -> str:
    return fill_prompt_template(
        template,
        DOCUMENT=strip_doc_tags(document),
        QUESTION=question,
    )


def build_faithfulness_prompt(
    template: str, *, document: str, question: str, response: str
) -> str:
    return fill_prompt_template(
        template,
        DOCUMENT=strip_doc_tags(document),
        QUESTION=question,
        RESPONSE=response,
    )


def build_quality_prompt(
    template: str, *, document: str, question: str, response: str
) -> str:
    return fill_prompt_template(
        template,
        DOCUMENT=strip_doc_tags(document),
        QUESTION=question,
        RESPONSE=response,
    )


def prepare_completeness_pool(
    sample: dict,
    *,
    max_candidate_docs: int,
    rng: random.Random,
) -> tuple[str, int, list[dict]]:
    """Build shuffled candidate pool for Discriminability Testing.

    Returns ``(documents_block, gold_display_id, ordered_ctxs)`` where
    ``gold_display_id`` is 1-based index in the shuffled list.
    """
    ctxs = sample.get("ctxs")
    if not isinstance(ctxs, list) or not ctxs:
        raise ValueError(f"Sample {sample.get('sample_id')!r} missing ctxs")
    gold_text = sample.get("ground_truth_text")
    if not isinstance(gold_text, str) or not gold_text.strip():
        raise ValueError(f"Sample {sample.get('sample_id')!r} missing ground_truth_text")
    gold_text = gold_text.strip()

    gold_idx = sample.get("ground_truth_document_idx")
    selected: list[dict] = []
    gold_item: dict | None = None
    for item in ctxs:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        cleaned = dict(item)
        cleaned["text"] = text.strip()
        is_gold = False
        if gold_idx is not None and item.get("document_idx") == gold_idx:
            is_gold = True
        elif cleaned["text"] == gold_text:
            is_gold = True
        if is_gold and gold_item is None:
            gold_item = cleaned
        else:
            selected.append(cleaned)

    if gold_item is None:
        gold_item = {
            "document_idx": gold_idx,
            "text": gold_text,
        }

    others = selected[: max(0, max_candidate_docs - 1)]
    pool = [gold_item] + others
    rng.shuffle(pool)
    pool = pool[:max_candidate_docs]

    gold_display_id = None
    for i, item in enumerate(pool, start=1):
        if item.get("text") == gold_text or (
            gold_idx is not None and item.get("document_idx") == gold_idx
        ):
            gold_display_id = i
            break
    if gold_display_id is None:
        raise ValueError(
            f"Sample {sample.get('sample_id')!r}: gold doc missing from completeness pool"
        )

    lines = []
    for i, item in enumerate(pool, start=1):
        lines.append(f"[{i}] {strip_doc_tags(item['text'])}")
    documents_block = "\n---\n".join(lines)
    return documents_block, gold_display_id, pool


def build_completeness_prompt(
    template: str, *, documents: str, question: str
) -> str:
    return fill_prompt_template(template, DOCUMENTS=documents, QUESTION=question)


def _chat_with_retries(
    chat: ChatFn,
    *,
    prompt: str,
    prompt_name: str,
    model: str,
    max_retries: int,
    print_llm_io: bool,
) -> str | None:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return chat(
                prompt=prompt,
                prompt_name=prompt_name,
                model=model,
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001 — ensemble skips failed models
            last_error = exc
            logger.warning(
                "Judge call failed model=%s prompt=%s attempt=%d/%d: %s",
                model,
                prompt_name,
                attempt,
                max_retries,
                exc,
            )
    if last_error is not None:
        logger.error(
            "Giving up on model=%s prompt=%s after %d retries: %s",
            model,
            prompt_name,
            max_retries,
            last_error,
        )
    return None


def score_sample_with_model(
    sample: dict,
    *,
    model: str,
    templates: dict[str, str],
    chat: ChatFn,
    max_candidate_docs: int,
    max_llm_retries: int,
    rng: random.Random,
    print_llm_io: bool,
) -> dict[str, Any] | None:
    """Run all four MTR-EVAL metrics for one sample with one judge model."""
    try:
        query, response = extract_turn_qa(sample)
        gold_text = str(sample["ground_truth_text"])
    except (KeyError, ValueError, TypeError) as exc:
        logger.warning("Skip sample %s: %s", sample.get("sample_id"), exc)
        return None

    documents_block, gold_display_id, pool = prepare_completeness_pool(
        sample, max_candidate_docs=max_candidate_docs, rng=rng
    )

    prompts = {
        "query_evidence_alignment": build_query_evidence_prompt(
            templates["judge_query_evidence"],
            document=gold_text,
            question=query,
        ),
        "evidence_completeness": build_completeness_prompt(
            templates["judge_evidence_completeness"],
            documents=documents_block,
            question=query,
        ),
        "answer_faithfulness": build_faithfulness_prompt(
            templates["judge_answer_faithfulness"],
            document=gold_text,
            question=query,
            response=response,
        ),
        "answer_quality": build_quality_prompt(
            templates["judge_answer_quality"],
            document=gold_text,
            question=query,
            response=response,
        ),
    }

    reasons: dict[str, str] = {}
    scores: dict[str, float | None] = {}

    # Query–Evidence Alignment (1–5)
    text = _chat_with_retries(
        chat,
        prompt=prompts["query_evidence_alignment"],
        prompt_name="judge_query_evidence",
        model=model,
        max_retries=max_llm_retries,
        print_llm_io=print_llm_io,
    )
    if text is None:
        return None
    reasons["query_evidence_alignment"] = text
    scores["query_evidence_alignment"] = parse_likert_1_5(text)

    # Evidence Completeness / Discriminability (0/1)
    text = _chat_with_retries(
        chat,
        prompt=prompts["evidence_completeness"],
        prompt_name="judge_evidence_completeness",
        model=model,
        max_retries=max_llm_retries,
        print_llm_io=print_llm_io,
    )
    if text is None:
        return None
    reasons["evidence_completeness"] = text
    picked = parse_document_id(text)
    if picked is None:
        scores["evidence_completeness"] = None
    else:
        scores["evidence_completeness"] = 1.0 if picked == gold_display_id else 0.0

    # Answer Faithfulness (1–5)
    text = _chat_with_retries(
        chat,
        prompt=prompts["answer_faithfulness"],
        prompt_name="judge_answer_faithfulness",
        model=model,
        max_retries=max_llm_retries,
        print_llm_io=print_llm_io,
    )
    if text is None:
        return None
    reasons["answer_faithfulness"] = text
    scores["answer_faithfulness"] = parse_likert_1_5(text)

    # Answer Quality (1–5)
    text = _chat_with_retries(
        chat,
        prompt=prompts["answer_quality"],
        prompt_name="judge_answer_quality",
        model=model,
        max_retries=max_llm_retries,
        print_llm_io=print_llm_io,
    )
    if text is None:
        return None
    reasons["answer_quality"] = text
    scores["answer_quality"] = parse_likert_1_5(text)

    if any(scores[key] is None for key in METRIC_KEYS):
        logger.warning(
            "Parse failure sample=%s model=%s scores=%s",
            sample.get("sample_id"),
            model,
            scores,
        )
        return None

    return {
        "model": model,
        "scores": {key: float(scores[key]) for key in METRIC_KEYS},
        "reasons": reasons,
        "completeness_gold_display_id": gold_display_id,
        "completeness_pool_size": len(pool),
        "picked_document_id": picked,
    }


def aggregate_model_scores(model_runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not model_runs:
        raise ValueError("No model runs to aggregate")
    ensemble: dict[str, float] = {}
    for key in METRIC_KEYS:
        values = [float(run["scores"][key]) for run in model_runs]
        ensemble[key] = sum(values) / float(len(values))
    ensemble["evidence_completeness_scaled"] = (
        ensemble["evidence_completeness"] * COMPLETENESS_SCALE
    )
    return {
        "scores": ensemble,
        "num_models": len(model_runs),
        "per_model": [
            {
                "model": run["model"],
                "scores": run["scores"],
                "picked_document_id": run.get("picked_document_id"),
                "completeness_gold_display_id": run.get("completeness_gold_display_id"),
            }
            for run in model_runs
        ],
        "reasons": {run["model"]: run["reasons"] for run in model_runs},
    }


def evaluate_one_sample(
    sample: dict,
    *,
    judge_models: list[str],
    templates: dict[str, str],
    chat: ChatFn,
    max_candidate_docs: int,
    max_llm_retries: int,
    rng: random.Random,
    print_llm_io: bool,
) -> dict[str, Any] | None:
    model_runs: list[dict[str, Any]] = []
    skipped_models: list[str] = []
    for model in judge_models:
        result = score_sample_with_model(
            sample,
            model=model,
            templates=templates,
            chat=chat,
            max_candidate_docs=max_candidate_docs,
            max_llm_retries=max_llm_retries,
            rng=rng,
            print_llm_io=print_llm_io,
        )
        if result is None:
            skipped_models.append(model)
            continue
        model_runs.append(result)
    if not model_runs:
        return None
    aggregated = aggregate_model_scores(model_runs)
    return {
        "sample_id": sample.get("sample_id"),
        "dialogue_id": sample.get("dialogue_id"),
        "turn": sample.get("turn"),
        "query": extract_turn_qa(sample)[0],
        "response": extract_turn_qa(sample)[1],
        "ground_truth_text": sample.get("ground_truth_text"),
        "scores": aggregated["scores"],
        "num_models": aggregated["num_models"],
        "skipped_models": skipped_models,
        "per_model": aggregated["per_model"],
        "reasons": aggregated["reasons"],
    }


def summarize_eval_results(details: list[dict[str, Any]]) -> dict[str, Any]:
    if not details:
        return {
            "num_samples": 0,
            "query_evidence_alignment": 0.0,
            "evidence_completeness": 0.0,
            "evidence_completeness_scaled": 0.0,
            "answer_faithfulness": 0.0,
            "answer_quality": 0.0,
            "mean_score": 0.0,
        }

    def _mean(key: str) -> float:
        values = [float(row["scores"][key]) for row in details]
        return sum(values) / float(len(values))

    qe = _mean("query_evidence_alignment")
    ec = _mean("evidence_completeness")
    af = _mean("answer_faithfulness")
    aq = _mean("answer_quality")
    ec_scaled = _mean("evidence_completeness_scaled")
    # Mean of the four paper-facing scores (completeness on 0–5 scale).
    mean_score = (qe + ec_scaled + af + aq) / 4.0
    return {
        "num_samples": len(details),
        "query_evidence_alignment": qe,
        "evidence_completeness": ec,
        "evidence_completeness_scaled": ec_scaled,
        "answer_faithfulness": af,
        "answer_quality": aq,
        "mean_score": mean_score,
    }
