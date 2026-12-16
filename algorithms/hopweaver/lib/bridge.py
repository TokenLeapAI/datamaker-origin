"""Bridge multi-hop question synthesis stages."""

from __future__ import annotations

import logging
import random
from datetime import datetime, timezone
from typing import Any, Callable

from lib.config import HopWeaverConfig
from lib.io_utils import fill_prompt_template, preview_text
from lib.parse import (
    parse_bridge_entity,
    parse_bridge_polish,
    parse_multi_hop,
    parse_sub_questions,
)
from lib.retrieve import retrieve

logger = logging.getLogger(__name__)

ChatFn = Callable[..., str]


def sample_source_doc(
    documents: list[dict],
    *,
    min_doc_chars: int,
    rng: random.Random,
    used_ids: set[str] | None = None,
) -> dict | None:
    candidates = [
        doc
        for doc in documents
        if len(doc["contents"]) >= min_doc_chars
        and (used_ids is None or doc["id"] not in used_ids)
    ]
    if not candidates:
        candidates = [
            doc for doc in documents if len(doc["contents"]) >= min_doc_chars
        ]
    if not candidates:
        return None
    return rng.choice(candidates)


def extract_bridge_entity(
    source_doc: dict,
    *,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    prompt = fill_prompt_template(
        templates["entity_extraction"],
        document_title=source_doc["title"],
        input_text=source_doc["contents"],
    )
    for attempt in range(config.max_llm_retries):
        raw = chat(prompt=prompt, prompt_name="entity_extraction", print_llm_io=print_llm_io)
        entity = parse_bridge_entity(raw)
        if entity is None:
            logger.info("Bridge entity parse failed (attempt %d)", attempt + 1)
            continue
        short = False
        for segment in entity["segments"]:
            if len(segment.split()) < 20:
                short = True
                break
        if short:
            logger.info("Bridge entity segment too short (attempt %d)", attempt + 1)
            continue
        entity["document_id"] = source_doc["id"]
        return entity
    return None


def generate_sub_questions(
    *,
    entity: dict,
    target_doc: dict,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    prompt = fill_prompt_template(
        templates["sub_question"],
        bridge_entity=entity["name"],
        entity_type=entity["type"],
        doc_a_segments=" ".join(entity["segments"]),
        doc_b_document=target_doc["contents"],
    )
    for attempt in range(config.max_llm_retries):
        raw = chat(prompt=prompt, prompt_name="sub_question", print_llm_io=print_llm_io)
        if "INVALID_BRIDGE_CONNECTION" in raw:
            logger.info("Invalid bridge connection for target=%s", target_doc["id"])
            return None
        parsed = parse_sub_questions(raw)
        if parsed is not None:
            return parsed
        logger.info("Sub-question parse failed (attempt %d)", attempt + 1)
    return None


def synthesize_multi_hop(
    sub_questions: dict,
    *,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    analysis = sub_questions["analysis"]
    analysis_text = (
        f"Bridge connection: {analysis['bridge_connection']}\n"
        f"Document A segments: {analysis['doc_a_seg']}\n"
        f"Document B segments: {analysis['doc_b_seg']}\n"
        f"Reasoning path: {analysis['reasoning_path']}"
    )
    sub_text_parts = []
    for idx, item in enumerate(sub_questions["sub_questions"], start=1):
        sub_text_parts.append(
            f"Sub-question {idx}: {item['question']}\nAnswer {idx}: {item['answer']}"
        )
    prompt = fill_prompt_template(
        templates["multi_hop_synthesis"],
        analysis=analysis_text,
        sub_questions="\n\n".join(sub_text_parts),
    )
    for attempt in range(config.max_llm_retries):
        raw = chat(
            prompt=prompt,
            prompt_name="multi_hop_synthesis",
            print_llm_io=print_llm_io,
        )
        parsed = parse_multi_hop(raw)
        if parsed is not None:
            return parsed
        logger.info("Multi-hop synthesis parse failed (attempt %d)", attempt + 1)
    return None


def polish_bridge_question(
    *,
    multi_hop: dict,
    sub_questions: dict,
    config: HopWeaverConfig,
    templates: dict[str, str],
    chat: ChatFn,
    print_llm_io: bool,
) -> dict | None:
    analysis = sub_questions["analysis"]
    sq = sub_questions["sub_questions"]
    prompt = fill_prompt_template(
        templates["bridge_polisher"],
        multi_hop_question=multi_hop["multi_hop_question"],
        answer=multi_hop["answer"],
        reasoning_path=multi_hop["reasoning_path"],
        sub_question_1=f"{sq[0]['question']} -> {sq[0]['answer']}",
        sub_question_2=f"{sq[1]['question']} -> {sq[1]['answer']}",
        doc_a_seg=analysis["doc_a_seg"],
        doc_b_seg=analysis["doc_b_seg"],
    )
    for attempt in range(config.max_llm_retries):
        raw = chat(prompt=prompt, prompt_name="bridge_polisher", print_llm_io=print_llm_io)
        parsed = parse_bridge_polish(raw)
        if parsed is not None:
            return parsed
        logger.info("Bridge polish parse failed (attempt %d)", attempt + 1)
    return {"status": "ERROR", "message": "polish_parse_failed"}


def project_bridge_record(record: dict, *, include_extra_fields: bool) -> dict:
    projected = {
        "question_type": record["question_type"],
        "resume_key": record["resume_key"],
        "source_doc_id": record["source_doc_id"],
        "target_doc_id": record["target_doc_id"],
        "bridge_entity": record["bridge_entity"],
        "question": record["question"],
        "answer": record["answer"],
        "polish_status": record["polish_status"],
    }
    if include_extra_fields:
        for key in (
            "source_doc",
            "target_doc",
            "bridge_entity_detail",
            "sub_questions",
            "multi_hop_question",
            "polish_result",
            "model",
            "generated_at",
        ):
            if key in record:
                projected[key] = record[key]
    return projected


def synthesize_one_bridge(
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
        logger.warning("No source document available for bridge synthesis")
        return None
    logger.info(
        "Bridge source doc=%s title=%r",
        source_doc["id"],
        preview_text(source_doc["title"]),
    )

    entity = extract_bridge_entity(
        source_doc,
        config=config,
        templates=templates,
        chat=chat,
        print_llm_io=print_llm_io,
    )
    if entity is None:
        logger.info("Failed to extract bridge entity from %s", source_doc["id"])
        return None
    logger.info(
        "Bridge entity=%r type=%r query=%r",
        entity["name"],
        entity["type"],
        preview_text(entity["query"]),
    )

    candidates = retrieve(
        index,
        query=entity["query"],
        source_text=" ".join(entity["segments"]),
        exclude_id=source_doc["id"],
        top_k=config.retrieval_topk,
        candidate_multiplier=config.retrieval_candidate_multiplier,
        retriever_type=config.retriever_type,
        lambda1=config.lambda1,
        lambda2=config.lambda2,
        lambda3=config.lambda3,
    )
    if not candidates:
        logger.info("No retrieval candidates for bridge entity %r", entity["name"])
        return None
    logger.info(
        "Retrieved %d candidates: %s",
        len(candidates),
        ", ".join(doc["id"] for doc in candidates),
    )

    for target_doc in candidates:
        logger.info("Trying target doc=%s", target_doc["id"])
        sub_questions = generate_sub_questions(
            entity=entity,
            target_doc=target_doc,
            config=config,
            templates=templates,
            chat=chat,
            print_llm_io=print_llm_io,
        )
        if sub_questions is None:
            continue
        multi_hop = synthesize_multi_hop(
            sub_questions,
            config=config,
            templates=templates,
            chat=chat,
            print_llm_io=print_llm_io,
        )
        if multi_hop is None:
            continue
        polish = polish_bridge_question(
            multi_hop=multi_hop,
            sub_questions=sub_questions,
            config=config,
            templates=templates,
            chat=chat,
            print_llm_io=print_llm_io,
        )
        if polish is None:
            polish = {"status": "ERROR", "message": "polish_failed"}
        status = str(polish.get("status", "ERROR")).upper()
        if status == "REJECTED":
            logger.info("Bridge question rejected by polisher")
            continue

        question = multi_hop["multi_hop_question"]
        answer = multi_hop["answer"]
        reasoning = multi_hop["reasoning_path"]
        if status in {"ADJUST", "REWORKED"}:
            question = polish.get("refined_question", question)
            answer = polish.get("answer", answer)
            reasoning = polish.get("refined_reasoning_path", reasoning)
            multi_hop = {
                **multi_hop,
                "multi_hop_question": question,
                "answer": answer,
                "reasoning_path": reasoning,
            }

        now = datetime.now(timezone.utc).isoformat()
        resume_key = f"{source_doc['id']}::{target_doc['id']}::{entity['name']}"
        record: dict[str, Any] = {
            "question_type": "bridge",
            "resume_key": resume_key,
            "source_doc_id": source_doc["id"],
            "target_doc_id": target_doc["id"],
            "bridge_entity": entity["name"],
            "question": question,
            "answer": answer,
            "polish_status": status,
            "source_doc": {
                "id": source_doc["id"],
                "title": source_doc["title"],
                "contents": source_doc["contents"],
            },
            "target_doc": {
                "id": target_doc["id"],
                "title": target_doc["title"],
                "contents": target_doc["contents"],
            },
            "bridge_entity_detail": entity,
            "sub_questions": sub_questions,
            "multi_hop_question": multi_hop,
            "polish_result": polish,
            "model": config.model,
            "generated_at": now,
        }
        used_source_ids.add(source_doc["id"])
        return record
    return None
