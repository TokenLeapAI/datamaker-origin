"""Comparison multi-hop question synthesis stages."""

from __future__ import annotations

import logging
import random
from datetime import datetime, timezone
from typing import Any, Callable

from lib.bridge import sample_source_doc
from lib.config import HopWeaverConfig
from lib.io_utils import fill_prompt_template, preview_text
from lib.parse import (
    parse_compare_entities,
    parse_compare_filter,
    parse_compare_query,
    parse_compare_question,
    parse_comparison_polish,
)
from lib.retrieve import retrieve

logger = logging.getLogger(__name__)

ChatFn = Callable[..., str]


def _attributes_list_str(attributes: list[dict]) -> str:
    return "\n".join(f"{item['name']}: {item['value']}" for item in attributes)


def extract_compare_entities(
    source_doc: dict,
    *,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    prompt = fill_prompt_template(
        templates["compare_entity_extraction"],
        document_title=source_doc["title"],
        input_text=source_doc["contents"],
    )
    for attempt in range(config.max_llm_retries):
        raw = chat(
            prompt=prompt,
            prompt_name="compare_entity_extraction",
            print_llm_io=print_llm_io,
        )
        parsed = parse_compare_entities(raw)
        if parsed is not None:
            parsed["document_id"] = source_doc["id"]
            parsed["contents"] = source_doc["contents"]
            parsed["title"] = source_doc["title"]
            return parsed
        logger.info("Compare entity parse failed (attempt %d)", attempt + 1)
    return None


def filter_compare_entities(
    entity_data: dict,
    *,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    attrs = entity_data["attributes"]
    prompt = fill_prompt_template(
        templates["compare_entity_filter"],
        subject_entity_name=entity_data["subject_entity"]["name"],
        subject_entity_type=entity_data["subject_entity"]["type"],
        attributes_list=_attributes_list_str(attrs),
    )
    scores = None
    for attempt in range(config.max_llm_retries):
        raw = chat(
            prompt=prompt,
            prompt_name="compare_entity_filter",
            print_llm_io=print_llm_io,
        )
        scores = parse_compare_filter(raw)
        if scores is not None:
            break
        logger.info("Compare filter parse failed (attempt %d)", attempt + 1)
    if scores is None:
        return None
    if scores["entity_score"] < config.entity_threshold:
        logger.info(
            "Entity concreteness %d < threshold %d",
            scores["entity_score"],
            config.entity_threshold,
        )
        return None
    kept_attrs = [
        item
        for item in scores["attribute_scores"]
        if item["comparability_score"] >= config.attribute_threshold
    ]
    if not kept_attrs:
        # Fall back to original attrs paired with parsed scores by name.
        by_name = {item["name"]: item for item in scores["attribute_scores"]}
        for attr in attrs:
            scored = by_name.get(attr["name"])
            if scored and scored["comparability_score"] >= config.attribute_threshold:
                kept_attrs.append(scored)
    if not kept_attrs:
        logger.info("No attributes passed comparability threshold")
        return None
    return {
        "document_id": entity_data["document_id"],
        "contents": entity_data["contents"],
        "title": entity_data["title"],
        "subject_entity": entity_data["subject_entity"],
        "attributes": [
            {"name": item["name"], "value": item["value"]} for item in kept_attrs
        ],
        "entity_score": scores["entity_score"],
        "attribute_scores": kept_attrs,
    }


def generate_compare_query(
    filtered: dict,
    *,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    prompt = fill_prompt_template(
        templates["compare_query_generator"],
        subject_entity_name=filtered["subject_entity"]["name"],
        subject_entity_type=filtered["subject_entity"]["type"],
        document_a_text=filtered["contents"],
        attributes_list_str_a=_attributes_list_str(filtered["attributes"]),
    )
    for attempt in range(config.max_llm_retries):
        raw = chat(
            prompt=prompt,
            prompt_name="compare_query_generator",
            print_llm_io=print_llm_io,
        )
        parsed = parse_compare_query(raw)
        if parsed is not None:
            parsed["entity_a"] = {
                "name": filtered["subject_entity"]["name"],
                "type": filtered["subject_entity"]["type"],
                "document_id": filtered["document_id"],
            }
            return parsed
        logger.info("Compare query parse failed (attempt %d)", attempt + 1)
    # Fallback diversified queries if LLM output is unusable.
    etype = filtered["subject_entity"]["type"]
    ename = filtered["subject_entity"]["name"]
    return {
        "query_type": "search_queries",
        "search_queries": [
            f"Other {etype} similar to {ename}",
            f"Examples of {etype} and their attributes",
            f"{etype} comparable to {ename}",
        ],
        "entity_a": {
            "name": ename,
            "type": etype,
            "document_id": filtered["document_id"],
        },
    }


def retrieve_compare_candidates(
    index,
    query_result: dict,
    *,
    config: HopWeaverConfig,
) -> list[dict]:
    exclude_id = query_result["entity_a"]["document_id"]
    if query_result["query_type"] == "recall_focused_verify":
        return retrieve(
            index,
            query=query_result["verification_query"],
            source_text=query_result.get("source_text", query_result["verification_query"]),
            exclude_id=exclude_id,
            top_k=config.retrieval_topk,
            candidate_multiplier=config.retrieval_candidate_multiplier,
            retriever_type=config.retriever_type,
            lambda1=config.lambda1,
            lambda2=config.lambda2,
            lambda3=config.lambda3,
        )

    seen: set[str] = set()
    merged: list[dict] = []
    for query in query_result["search_queries"]:
        docs = retrieve(
            index,
            query=query,
            source_text=query,
            exclude_id=exclude_id,
            top_k=config.retrieval_topk,
            candidate_multiplier=config.retrieval_candidate_multiplier,
            retriever_type=config.retriever_type,
            lambda1=config.lambda1,
            lambda2=config.lambda2,
            lambda3=config.lambda3,
        )
        for doc in docs:
            if doc["id"] in seen:
                continue
            seen.add(doc["id"])
            merged.append(doc)
            if len(merged) >= config.retrieval_topk:
                return merged
    return merged


def build_compare_question(
    filtered: dict,
    candidate_doc: dict,
    query_result: dict,
    *,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    target_info = ""
    if (
        query_result.get("query_type") == "recall_focused_verify"
        and query_result.get("entity_b_name")
        and query_result.get("attribute_x")
    ):
        target_info = (
            f"\nFocused Comparison Target: suggested entity "
            f"{query_result['entity_b_name']}; primary attribute "
            f"{query_result['attribute_x']}\n"
        )
    prompt = fill_prompt_template(
        templates["compare_question_builder"],
        subject_entity_name=filtered["subject_entity"]["name"],
        subject_entity_type=filtered["subject_entity"]["type"],
        document_a_text=filtered["contents"],
        attributes_list_str_a=_attributes_list_str(filtered["attributes"]),
        document_b_text=candidate_doc["contents"],
        target_info=target_info,
    )
    for attempt in range(config.max_llm_retries):
        raw = chat(
            prompt=prompt,
            prompt_name="compare_question_builder",
            print_llm_io=print_llm_io,
        )
        parsed = parse_compare_question(raw)
        if parsed is not None:
            parsed["document_a"] = filtered
            parsed["document_b"] = {
                "id": candidate_doc["id"],
                "title": candidate_doc["title"],
                "contents": candidate_doc["contents"],
            }
            parsed["success"] = True
            return parsed
        if raw.strip().upper().startswith("FAIL"):
            logger.info("Compare builder FAIL for target=%s", candidate_doc["id"])
            return None
        logger.info("Compare builder parse failed (attempt %d)", attempt + 1)
    return None


def polish_compare_question(
    built: dict,
    *,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    prompt = fill_prompt_template(
        templates["comparison_polisher"],
        entity_a_name=built["entity_a"],
        entity_b_name=built["entity_b"],
        attribute_compared=built["attribute_compared"],
        original_question=built["multi_hop_question"],
        original_answer=built["answer"],
        fact_entity_a=built["fact_entity_a"],
        fact_entity_b=built["fact_entity_b"],
        document_a_context=built["relevant_paragraph_a"],
        document_b_context=built["relevant_paragraph_b"],
    )
    for attempt in range(config.max_llm_retries):
        raw = chat(
            prompt=prompt,
            prompt_name="comparison_polisher",
            print_llm_io=print_llm_io,
        )
        parsed = parse_comparison_polish(raw)
        if parsed is not None:
            return parsed
        logger.info("Comparison polish parse failed (attempt %d)", attempt + 1)
    return {"status": "ERROR", "message": "polish_parse_failed"}


def project_comparison_record(record: dict, *, include_extra_fields: bool) -> dict:
    projected = {
        "question_type": record["question_type"],
        "resume_key": record["resume_key"],
        "source_doc_id": record["source_doc_id"],
        "target_doc_id": record["target_doc_id"],
        "entity_a": record["entity_a"],
        "entity_b": record["entity_b"],
        "attribute_compared": record["attribute_compared"],
        "question": record["question"],
        "answer": record["answer"],
        "polish_status": record["polish_status"],
    }
    if include_extra_fields:
        for key in (
            "facts",
            "relevant_paragraphs",
            "document_a",
            "document_b",
            "query_result",
            "polish_result",
            "model",
            "generated_at",
        ):
            if key in record:
                projected[key] = record[key]
    return projected


def synthesize_one_comparison(
    *,
    documents: list[dict],
    index,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    rng: random.Random,
    print_llm_io: bool,
    used_source_ids: set[str],
) -> dict | None:
    source_doc = sample_source_doc(
        documents,
        min_doc_chars=config.min_doc_chars,
        rng=rng,
        used_ids=used_source_ids,
    )
    if source_doc is None:
        logger.warning("No source document available for comparison synthesis")
        return None
    logger.info(
        "Comparison source doc=%s title=%r",
        source_doc["id"],
        preview_text(source_doc["title"]),
    )

    entity_data = extract_compare_entities(
        source_doc,
        config=config,
        templates=templates,
        chat=chat,
        print_llm_io=print_llm_io,
    )
    if entity_data is None:
        return None
    logger.info(
        "Compare subject=%r attrs=%d",
        entity_data["subject_entity"]["name"],
        len(entity_data["attributes"]),
    )

    filtered = filter_compare_entities(
        entity_data,
        config=config,
        templates=templates,
        chat=chat,
        print_llm_io=print_llm_io,
    )
    if filtered is None:
        return None

    query_result = generate_compare_query(
        filtered,
        config=config,
        templates=templates,
        chat=chat,
        print_llm_io=print_llm_io,
    )
    if query_result is None:
        return None
    query_result["source_text"] = filtered["contents"]
    logger.info("Compare query_type=%s", query_result["query_type"])

    candidates = retrieve_compare_candidates(index, query_result, config=config)
    if not candidates:
        logger.info("No comparison retrieval candidates")
        return None
    logger.info(
        "Comparison candidates: %s",
        ", ".join(doc["id"] for doc in candidates),
    )

    for candidate in candidates:
        built = build_compare_question(
            filtered,
            candidate,
            query_result,
            config=config,
            templates=templates,
            chat=chat,
            print_llm_io=print_llm_io,
        )
        if built is None:
            continue
        polish = polish_compare_question(
            built,
            config=config,
            templates=templates,
            chat=chat,
            print_llm_io=print_llm_io,
        )
        if polish is None:
            polish = {"status": "ERROR", "message": "polish_failed"}
        status = str(polish.get("status", "ERROR")).upper()
        if status == "REJECTED":
            logger.info("Comparison question rejected by polisher")
            continue

        question = built["multi_hop_question"]
        answer = built["answer"]
        if status in {"ADJUST", "REWORKED"}:
            question = polish.get("refined_question", question)
            answer = polish.get("refined_answer", answer)

        now = datetime.now(timezone.utc).isoformat()
        resume_key = (
            f"{source_doc['id']}::{candidate['id']}::"
            f"{built['entity_a']}::{built['entity_b']}::{built['attribute_compared']}"
        )
        record: dict[str, Any] = {
            "question_type": "comparison",
            "resume_key": resume_key,
            "source_doc_id": source_doc["id"],
            "target_doc_id": candidate["id"],
            "entity_a": built["entity_a"],
            "entity_b": built["entity_b"],
            "attribute_compared": built["attribute_compared"],
            "question": question,
            "answer": answer,
            "polish_status": status,
            "facts": {
                "fact_entity_a": built["fact_entity_a"],
                "fact_entity_b": built["fact_entity_b"],
            },
            "relevant_paragraphs": {
                "relevant_paragraph_a": built["relevant_paragraph_a"],
                "relevant_paragraph_b": built["relevant_paragraph_b"],
            },
            "document_a": filtered,
            "document_b": built["document_b"],
            "query_result": {
                k: v for k, v in query_result.items() if k != "source_text"
            },
            "polish_result": polish,
            "model": config.model,
            "generated_at": now,
        }
        used_source_ids.add(source_doc["id"])
        return record
    return None
