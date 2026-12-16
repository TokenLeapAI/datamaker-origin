"""FictionalQA pipeline stage helpers."""

from __future__ import annotations

import logging
import random
import re
from datetime import datetime, timezone
from typing import Any, Callable

from lib.config import FictionalQAConfig, prompt_path
from lib.ids import make_event_id, make_fiction_id, make_question_id, parse_question_string_id
from lib.parse import (
    parse_fictsheet_sections,
    parse_grade_response,
    parse_mcq_distractors,
    parse_qa_yaml,
    parse_seed_response,
)
from lib.prompt_templates import load_chat_template, load_style_descriptions

logger = logging.getLogger(__name__)

ChatFn = Callable[..., str]

PREVIEW_MAX_LEN = 100
LONG_PREVIEW_MAX_LEN = 160


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def preview_text(text: str, *, max_len: int = PREVIEW_MAX_LEN) -> str:
    stripped = (text or "").strip().replace("\n", " ")
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."


def text_stats(text: str) -> dict[str, int]:
    stripped = (text or "").strip()
    words = stripped.split()
    return {
        "chars": len(stripped),
        "words": len(words),
        "lines": stripped.count("\n") + 1 if stripped else 0,
    }


def sample_inspiration_words(words: list[str], rng: random.Random, k: int) -> list[str]:
    if not words:
        raise ValueError("inspiration word bank is empty")
    if len(words) >= k:
        return rng.sample(words, k)
    return [rng.choice(words) for _ in range(k)]


def pick_keywords(text: str, rng: random.Random, k: int = 3) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z\-']{2,}", text)
    stop = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "were",
        "was",
        "are",
        "have",
        "has",
        "had",
        "into",
        "about",
        "their",
        "they",
        "them",
        "been",
        "also",
        "will",
        "would",
        "could",
        "should",
        "which",
        "while",
        "where",
        "when",
        "entities",
        "events",
        "locations",
        "times",
        "reasons",
    }
    candidates = [tok for tok in tokens if tok.lower() not in stop]
    uniq: list[str] = []
    seen: set[str] = set()
    for tok in candidates:
        key = tok.lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(tok)
    if not uniq:
        uniq = ["harbor", "lantern", "granite"]
    if len(uniq) >= k:
        return rng.sample(uniq, k)
    return [rng.choice(uniq) for _ in range(k)]


def generate_seeds(
    config: FictionalQAConfig,
    word_bank: list[str],
    rng: random.Random,
    chat: ChatFn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    system, user_tmpl = load_chat_template(prompt_path("create_seed"))
    seeds: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    for index in range(config.n_seeds):
        event_id = make_event_id(index)
        inspiration = sample_inspiration_words(word_bank, rng, config.n_inspiration_words)
        year = rng.randint(config.year_min, config.year_max)
        user = user_tmpl.format(year=year, inspiration=inspiration)
        logger.info(
            "seed [%d/%d] event=%s year=%s inspiration=%s",
            index + 1,
            config.n_seeds,
            event_id,
            year,
            inspiration,
        )
        raw = chat(
            user,
            system=system,
            temperature=config.seed_temperature,
            max_tokens=config.seed_max_tokens,
            stage="seed",
        )
        seed = parse_seed_response(raw)
        ok = bool(seed)
        raw_rows.append(
            {
                "event_id": event_id,
                "year": year,
                "inspiration_words": inspiration,
                "ok": ok,
                "raw_response": raw,
                "parsed_seed": seed,
                "raw_chars": len(raw or ""),
                "parsed_chars": len(seed),
            }
        )
        if not ok:
            logger.warning("empty seed for event %s; skipping", event_id)
            continue
        row = {
            "event_id": event_id,
            "seed": seed,
            "year": year,
            "inspiration_words": inspiration,
            "model": config.model,
            "generated_at": utc_now(),
        }
        seeds.append(row)
        logger.info(
            "seed ok event=%s year=%s words=%s chars=%d preview=%r",
            event_id,
            year,
            inspiration,
            len(seed),
            preview_text(seed),
        )
    return seeds, raw_rows


def generate_fictsheets(
    config: FictionalQAConfig,
    seeds: list[dict[str, Any]],
    chat: ChatFn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    system, user_tmpl = load_chat_template(prompt_path("grow_fictsheet"))
    rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    total = len(seeds)
    for index, seed_row in enumerate(seeds, start=1):
        event_id = seed_row["event_id"]
        logger.info(
            "fictsheet [%d/%d] event=%s seed_preview=%r",
            index,
            total,
            event_id,
            preview_text(seed_row["seed"]),
        )
        user = user_tmpl.format(seed=seed_row["seed"])
        raw = chat(
            user,
            system=system,
            temperature=config.fictsheet_temperature,
            max_tokens=config.fictsheet_max_tokens,
            stage="fictsheet",
        )
        sections = parse_fictsheet_sections(raw)
        section_lens = {key: len(value or "") for key, value in sections.items()}
        fictsheet = raw.strip()
        ok = bool(fictsheet)
        raw_rows.append(
            {
                "event_id": event_id,
                "ok": ok,
                "raw_response": raw,
                "section_chars": section_lens,
                "sections_found": [k for k, v in section_lens.items() if v > 0],
                **text_stats(fictsheet),
            }
        )
        row = {
            "event_id": event_id,
            "fictsheet": fictsheet,
            "entities": sections.get("entities", ""),
            "events": sections.get("events", ""),
            "locations": sections.get("locations", ""),
            "times": sections.get("times", ""),
            "reasons": sections.get("reasons", ""),
            "model": config.model,
            "generated_at": utc_now(),
        }
        rows.append(row)
        logger.info(
            "fictsheet ok event=%s chars=%d words=%d sections=%s preview=%r",
            event_id,
            len(fictsheet),
            text_stats(fictsheet)["words"],
            section_lens,
            preview_text(fictsheet, max_len=LONG_PREVIEW_MAX_LEN),
        )
    return rows, raw_rows


def generate_fictions(
    config: FictionalQAConfig,
    seeds: list[dict[str, Any]],
    fictsheets: list[dict[str, Any]],
    rng: random.Random,
    chat: ChatFn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    system, user_tmpl = load_chat_template(prompt_path("write_fiction"))
    styles = load_style_descriptions(prompt_path("styles"))
    seed_by_id = {row["event_id"]: row for row in seeds}
    rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    planned = sum(
        max(0, count) * len(fictsheets) for count in config.documents_per_style.values()
    )
    done = 0

    for sheet in fictsheets:
        event_id = sheet["event_id"]
        seed = seed_by_id[event_id]["seed"]
        for style, count in config.documents_per_style.items():
            if count <= 0:
                continue
            style_desc = styles[style]
            for num in range(count):
                done += 1
                keywords = pick_keywords(sheet["fictsheet"], rng, 3)
                logger.info(
                    "fiction [%d/%d] event=%s style=%s num=%d keywords=%s",
                    done,
                    planned,
                    event_id,
                    style,
                    num,
                    keywords,
                )
                user = user_tmpl.format(
                    seed=seed,
                    fictsheet=sheet["fictsheet"],
                    style_desc=style_desc,
                    keywords=", ".join(keywords),
                )
                raw = chat(
                    user,
                    system=system,
                    temperature=config.fiction_temperature,
                    max_tokens=config.fiction_max_tokens,
                    stage="fiction",
                )
                fiction = raw.strip()
                fiction_id = make_fiction_id(event_id, style, num)
                ok = bool(fiction)
                stats = text_stats(fiction)
                raw_rows.append(
                    {
                        "event_id": event_id,
                        "fiction_id": fiction_id,
                        "style": style,
                        "num": num,
                        "keywords": keywords,
                        "ok": ok,
                        "raw_response": raw,
                        **stats,
                    }
                )
                if not ok:
                    logger.warning("empty fiction event=%s style=%s num=%d", event_id, style, num)
                    continue
                row = {
                    "event_id": event_id,
                    "fiction_id": fiction_id,
                    "style": style,
                    "fiction": fiction,
                    "keywords": keywords,
                    "model": config.model,
                    "generated_at": utc_now(),
                }
                rows.append(row)
                logger.info(
                    "fiction ok %s chars=%d words=%d preview=%r",
                    fiction_id,
                    stats["chars"],
                    stats["words"],
                    preview_text(fiction, max_len=LONG_PREVIEW_MAX_LEN),
                )
    return rows, raw_rows


def generate_fict_qa(
    config: FictionalQAConfig,
    seeds: list[dict[str, Any]],
    fictsheets: list[dict[str, Any]],
    fictions: list[dict[str, Any]],
    chat: ChatFn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    system, user_tmpl = load_chat_template(prompt_path("fict_qa"))
    system = system.replace("{qa_per_fiction}", str(config.qa_per_fiction))
    seed_by_id = {row["event_id"]: row for row in seeds}
    sheet_by_id = {row["event_id"]: row for row in fictsheets}
    rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    seen_by_event: dict[str, dict[str, str]] = {}
    total = len(fictions)

    for index, fiction_row in enumerate(fictions, start=1):
        event_id = fiction_row["event_id"]
        fiction_id = fiction_row["fiction_id"]
        seed = seed_by_id[event_id]["seed"]
        fictsheet = sheet_by_id[event_id]["fictsheet"]
        logger.info(
            "fict_qa [%d/%d] fiction=%s style=%s fiction_chars=%d",
            index,
            total,
            fiction_id,
            fiction_row["style"],
            len(fiction_row["fiction"]),
        )
        user_message = (
            f"{seed}\n\n{fictsheet}\n\n"
            f"Fiction style={fiction_row['style']}:\n{fiction_row['fiction']}"
        )
        user = user_tmpl.format(user_message=user_message)
        raw = chat(
            user,
            system=system,
            temperature=config.qa_temperature,
            max_tokens=config.qa_max_tokens,
            stage="fict_qa",
        )
        parsed = parse_qa_yaml(raw)
        kept = min(len(parsed), config.qa_per_fiction) if parsed else 0
        ok = bool(parsed)
        question_previews: list[dict[str, Any]] = []
        raw_rows.append(
            {
                "event_id": event_id,
                "fiction_id": fiction_id,
                "ok": ok,
                "raw_response": raw,
                "parsed_count": len(parsed),
                "kept_count": kept,
                "questions": question_previews,
            }
        )
        if not parsed:
            logger.warning("no QA parsed for %s", fiction_id)
            continue
        event_seen = seen_by_event.setdefault(event_id, {})
        for q_index, qa in enumerate(parsed[: config.qa_per_fiction]):
            question_id = make_question_id(fiction_id, q_index)
            question_key = qa["question"].lower()
            duplicate_relationship = None
            duplicate_root = question_id
            if question_key in event_seen:
                duplicate_relationship = "exact"
                duplicate_root = event_seen[question_key]
            else:
                event_seen[question_key] = question_id
            question_previews.append(
                {
                    "question_id": question_id,
                    "question": qa["question"],
                    "span_answer": qa["span_answer"],
                    "natural_answer": qa["natural_answer"],
                    "duplicate_relationship": duplicate_relationship,
                    "duplicate_root": duplicate_root,
                }
            )
            row = {
                "event_id": event_id,
                "fiction_id": fiction_id,
                "question_id": question_id,
                "question_num": f"{q_index:03d}",
                "fict": qa["fict"],
                "question": qa["question"],
                "span_answer": qa["span_answer"],
                "natural_answer": qa["natural_answer"],
                "duplicate_relationship": duplicate_relationship,
                "duplicate_root": duplicate_root,
                "model": config.model,
                "generated_at": utc_now(),
            }
            rows.append(row)
            logger.info(
                "fict_qa item %s dup=%s q=%r a=%r",
                question_id,
                duplicate_relationship or "root",
                preview_text(qa["question"]),
                preview_text(qa["natural_answer"]),
            )
        logger.info(
            "fict_qa done %s parsed=%d kept=%d roots_so_far=%d",
            fiction_id,
            len(parsed),
            kept,
            sum(1 for r in rows if r.get("duplicate_relationship") != "exact"),
        )
    return rows, raw_rows


def _root_questions(fict_qa: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in fict_qa if row.get("duplicate_relationship") != "exact"]


def grade_answers(
    config: FictionalQAConfig,
    fict_qa: list[dict[str, Any]],
    fictions: list[dict[str, Any]],
    *,
    mode: str,
    chat: ChatFn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if mode not in {"blind", "informed"}:
        raise ValueError(f"unsupported grade mode: {mode}")
    attempt_name = "attempt_blind" if mode == "blind" else "attempt_informed"
    attempt_system, attempt_user_tmpl = load_chat_template(prompt_path(attempt_name))
    grade_system, grade_user_tmpl = load_chat_template(prompt_path("grade_answer"))
    fiction_by_id = {row["fiction_id"]: row["fiction"] for row in fictions}
    grades: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    roots = _root_questions(fict_qa)
    total = len(roots)

    for index, row in enumerate(roots, start=1):
        question_id = row["question_id"]
        fiction_id, _, _ = parse_question_string_id(question_id)
        fiction = fiction_by_id.get(fiction_id, "")
        logger.info(
            "%s attempt [%d/%d] question=%s q=%r gold=%r",
            mode,
            index,
            total,
            question_id,
            preview_text(row["question"]),
            preview_text(row["natural_answer"]),
        )
        if mode == "blind":
            attempt_user = attempt_user_tmpl.format(question=row["question"])
        else:
            attempt_user = attempt_user_tmpl.format(source=fiction, question=row["question"])
        attempted = chat(
            attempt_user,
            system=attempt_system,
            temperature=config.attempt_temperature,
            max_tokens=config.attempt_max_tokens,
            stage=f"{mode}_attempt",
        ).strip()

        grade_raw = ""
        if "UNKNOWN_ANSWER" in attempted.upper():
            reasoning, is_correct = "UNKNOWN_ANSWER", False
            logger.info(
                "%s attempt %s -> UNKNOWN_ANSWER (auto incorrect)",
                mode,
                question_id,
            )
        else:
            grade_user = grade_user_tmpl.format(
                fiction=fiction if mode == "informed" else "(no document; blind evaluation)",
                question=row["question"],
                span_answer=row["span_answer"],
                natural_answer=row["natural_answer"],
                attempted_answer=attempted,
            )
            grade_raw = chat(
                grade_user,
                system=grade_system,
                temperature=config.grade_temperature,
                max_tokens=config.grade_max_tokens,
                stage=f"{mode}_grade",
            )
            reasoning, parsed_correct = parse_grade_response(grade_raw)
            if parsed_correct is None:
                logger.warning("malformed grade for %s mode=%s; treating as incorrect", question_id, mode)
                is_correct = False
            else:
                is_correct = parsed_correct

        grade_row = {
            "event_id": row["event_id"],
            "fiction_id": fiction_id,
            "question_id": question_id,
            "question": row["question"],
            "span_answer": row["span_answer"],
            "natural_answer": row["natural_answer"],
            "answer": attempted,
            "grade": int(is_correct),
            "reasoning": reasoning,
            "context": mode,
            "model": config.model,
            "generated_at": utc_now(),
        }
        grades.append(grade_row)
        raw_rows.append(
            {
                "event_id": row["event_id"],
                "fiction_id": fiction_id,
                "question_id": question_id,
                "context": mode,
                "question": row["question"],
                "gold_natural_answer": row["natural_answer"],
                "attempt_raw": attempted,
                "grade_raw": grade_raw,
                "parsed_grade": int(is_correct),
                "reasoning": reasoning,
                "unknown_answer": "UNKNOWN_ANSWER" in attempted.upper(),
            }
        )
        logger.info(
            "%s grade question=%s correct=%s attempt=%r reasoning=%r",
            mode,
            question_id,
            is_correct,
            preview_text(attempted),
            preview_text(reasoning),
        )
    return grades, raw_rows


def filter_infeasible_qa(
    fict_qa: list[dict[str, Any]],
    blind_grades: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    blind_by_qid = {row["question_id"]: row for row in blind_grades}
    filtered: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for row in _root_questions(fict_qa):
        question_id = row["question_id"]
        grade = blind_by_qid.get(question_id)
        if grade is None:
            decision = {
                "question_id": question_id,
                "kept": False,
                "reason": "missing_blind_grade",
                "blind_grade": None,
                "question": row["question"],
                "natural_answer": row["natural_answer"],
            }
            decisions.append(decision)
            logger.info("filter drop %s reason=missing_blind_grade", question_id)
            continue
        blind_grade = int(grade.get("grade", 1))
        # Infeasible = model cannot answer correctly without the fiction.
        kept = blind_grade == 0
        decision = {
            "question_id": question_id,
            "kept": kept,
            "reason": "blind_incorrect_infeasible" if kept else "blind_correct_feasible",
            "blind_grade": blind_grade,
            "blind_answer": grade.get("answer"),
            "blind_reasoning": grade.get("reasoning"),
            "question": row["question"],
            "natural_answer": row["natural_answer"],
        }
        decisions.append(decision)
        if kept:
            filtered.append(
                {
                    **row,
                    "blind_answer": grade.get("answer"),
                    "blind_reasoning": grade.get("reasoning"),
                    "infeasible": True,
                }
            )
            logger.info(
                "filter keep %s (infeasible) q=%r gold=%r blind=%r",
                question_id,
                preview_text(row["question"]),
                preview_text(row["natural_answer"]),
                preview_text(str(grade.get("answer") or "")),
            )
        else:
            logger.info(
                "filter drop %s (feasible without fiction) q=%r blind=%r",
                question_id,
                preview_text(row["question"]),
                preview_text(str(grade.get("answer") or "")),
            )
    return filtered, decisions


def generate_mcqs(
    config: FictionalQAConfig,
    seeds: list[dict[str, Any]],
    fictsheets: list[dict[str, Any]],
    fictions: list[dict[str, Any]],
    filtered_qa: list[dict[str, Any]],
    chat: ChatFn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    system, user_tmpl = load_chat_template(prompt_path("create_mcq"))
    seed_by_id = {row["event_id"]: row for row in seeds}
    sheet_by_id = {row["event_id"]: row for row in fictsheets}
    fiction_by_id = {row["fiction_id"]: row for row in fictions}
    rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    total = len(filtered_qa)

    for index, qa in enumerate(filtered_qa, start=1):
        event_id = qa["event_id"]
        fiction_id = qa["fiction_id"]
        logger.info(
            "mcq [%d/%d] question=%s q=%r gold=%r",
            index,
            total,
            qa["question_id"],
            preview_text(qa["question"]),
            preview_text(qa["natural_answer"]),
        )
        user = user_tmpl.format(
            seed=seed_by_id[event_id]["seed"],
            fictsheet=sheet_by_id[event_id]["fictsheet"],
            fiction=fiction_by_id[fiction_id]["fiction"],
            question=qa["question"],
            correct_answer=qa["natural_answer"],
        )
        raw = chat(
            user,
            system=system,
            temperature=config.mcq_temperature,
            max_tokens=config.mcq_max_tokens,
            stage="mcq",
        )
        distractors = parse_mcq_distractors(raw)
        correct = qa["natural_answer"]
        cleaned = [d for d in distractors if d.strip().lower() != correct.strip().lower()]
        ok = len(cleaned) >= 3
        raw_rows.append(
            {
                "event_id": event_id,
                "fiction_id": fiction_id,
                "question_id": qa["question_id"],
                "ok": ok,
                "raw_response": raw,
                "parsed_distractors": distractors,
                "cleaned_distractors": cleaned[:3] if ok else cleaned,
                "correct_answer": correct,
            }
        )
        if not ok:
            logger.warning("MCQ distractors incomplete for %s (got %d)", qa["question_id"], len(cleaned))
            continue
        choices = [correct] + cleaned[:3]
        row = {
            "event_id": event_id,
            "fiction_id": fiction_id,
            "question_id": qa["question_id"],
            "question": qa["question"],
            "natural_answer": correct,
            "span_answer": qa["span_answer"],
            "choices": choices,
            "target_idx": 0,
            "distractors": cleaned[:3],
            "model": config.model,
            "generated_at": utc_now(),
        }
        rows.append(row)
        logger.info(
            "mcq ok %s choices=%s",
            qa["question_id"],
            [preview_text(c, max_len=60) for c in choices],
        )
    return rows, raw_rows
