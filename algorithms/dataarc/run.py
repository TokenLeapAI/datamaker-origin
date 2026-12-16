#!/usr/bin/env python3
"""DataArc local-document SDG: ingest → synthesize QA → difficulty filter (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.chunk import chunk_documents  # noqa: E402
from lib.config import DataArcConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    fill_prompt_template,
    load_demo_examples,
    load_documents_jsonl,
    load_text_prompt,
    write_jsonl,
)
from lib.llm_utils import chat, make_client, preview_text  # noqa: E402
from lib.logging_utils import setup_logging  # noqa: E402
from lib.parse import (  # noqa: E402
    format_output_instruction,
    merge_domain_keywords,
    parse_keyword_list,
    parse_sample_dict,
)
from lib.retrieve import retrieve_passages  # noqa: E402
from lib.validate import (  # noqa: E402
    categorize_by_score,
    majority_vote_output,
    score_sample,
)

logger = logging.getLogger(__name__)

MINIMUM_SAMPLE_KEYS = ("input", "output")
EXTRA_SAMPLE_KEYS = ("score", "model", "generated_at", "rewrite_label", "id")


def project_record(
    record: dict,
    keys: tuple[str, ...],
    extra: tuple[str, ...],
    *,
    include_extra: bool,
) -> dict:
    projected = {key: record[key] for key in keys if key in record}
    if include_extra:
        for key in extra:
            if key in record and key not in projected:
                projected[key] = record[key]
    return projected


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_eval_prompt(sample_input: str, combined_output_instruction: str) -> str:
    prompt = str(sample_input)
    if combined_output_instruction:
        prompt += " " + combined_output_instruction
    return prompt


def make_llm_judge(
    client: OpenAI,
    config: DataArcConfig,
    template: str,
    *,
    print_llm_io: bool,
) -> Callable[[str, str, str], bool]:
    def judge(question: str, ground_truth: str, predicted: str) -> bool:
        prompt = fill_prompt_template(
            template,
            question=question,
            ground_truth=ground_truth,
            predicted=predicted,
        )
        result = chat(
            client,
            model=config.base_model,
            temperature=0.0,
            top_p=config.top_p,
            max_tokens=16,
            reasoning=config.reasoning,
            prompt=prompt,
            prompt_name="llm_judge_comparison",
            print_llm_io=print_llm_io,
        )
        text = (result.content or "").strip().lower()
        first = text.split()[0].strip(".:;,") if text else ""
        if first == "correct":
            return True
        if first == "incorrect":
            return False
        if "incorrect" in text:
            return False
        return "correct" in text


def evaluate_dataset(
    samples: list[dict[str, str]],
    *,
    client: OpenAI,
    config: DataArcConfig,
    combined_output_instruction: str,
    n: int,
    temperature: float,
    llm_judge_fn: Callable[[str, str, str], bool] | None,
    print_llm_io: bool,
    stage_name: str,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples, start=1):
        prompt = build_eval_prompt(sample["input"], combined_output_instruction)
        predictions: list[str] = []
        for draw in range(n):
            result = chat(
                client,
                model=config.base_model,
                temperature=temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=prompt,
                prompt_name=f"{stage_name}_eval_{draw + 1}",
                print_llm_io=print_llm_io,
            )
            predictions.append(result.content or "")
        record = score_sample(
            sample=sample,
            predictions=predictions,
            answer_tag=config.answer_tag,
            comparison_method=config.comparison_method,
            numeric_tolerance=config.numeric_tolerance,
            llm_judge_fn=llm_judge_fn,
        )
        logger.info(
            "[%d/%d] %s score=%.3f input=%s",
            idx,
            len(samples),
            stage_name,
            record["score"],
            preview_text(sample["input"]),
        )
        scored.append(record)
    return scored


def rewrite_samples(
    labeled: list[dict[str, Any]],
    *,
    client: OpenAI,
    config: DataArcConfig,
    combined_output_instruction: str,
    harder_template: str,
    simpler_template: str,
    print_llm_io: bool,
) -> list[dict[str, str]]:
    rewritten: list[dict[str, str]] = []
    for idx, item in enumerate(labeled, start=1):
        label = item["label"]
        sample = item["sample"]
        if label == "learnable":
            logger.info("[%d/%d] rewrite keep learnable", idx, len(labeled))
            rewritten.append({"input": sample["input"], "output": sample["output"]})
            continue

        is_harder = label == "solved"
        template = harder_template if is_harder else simpler_template
        temperature = (
            config.harder_temperature if is_harder else config.easier_temperature
        )
        prompt = fill_prompt_template(
            template,
            sample=str({"input": sample["input"], "output": sample["output"]}),
            input_instruction=config.input_instruction,
            output_instruction=combined_output_instruction,
        )
        result = chat(
            client,
            model=config.model,
            temperature=temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=prompt,
            prompt_name="harder_sample" if is_harder else "simpler_sample",
            print_llm_io=print_llm_io,
        )
        parsed = parse_sample_dict(result.content or "")
        if parsed is None:
            logger.warning(
                "[%d/%d] rewrite parse failed (%s); keeping original",
                idx,
                len(labeled),
                label,
            )
            rewritten.append({"input": sample["input"], "output": sample["output"]})
        else:
            logger.info(
                "[%d/%d] rewrite %s → %s",
                idx,
                len(labeled),
                label,
                preview_text(parsed["input"]),
            )
            rewritten.append(parsed)
    return rewritten


def run_pipeline(
    config: DataArcConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    seed = config.random_seed if config.random_seed is not None else random.randrange(2**31)
    rng = random.Random(seed)
    logger.info("random_seed=%s", seed)

    documents = load_documents_jsonl(config.documents)
    demos = load_demo_examples(config.demo_examples)
    logger.info("Loaded %d documents, %d demo examples", len(documents), len(demos))

    # Stage A.1–A.2: chunk (text fixtures stand in for MinerU PDF parse)
    chunks = chunk_documents(
        documents,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        max_chunks=config.max_chunks,
    )
    if not chunks:
        logger.error("No chunks produced from documents")
        return 1
    passage_records = [
        {"id": c.id, "doc_id": c.doc_id, "index": c.index, "text": c.text}
        for c in chunks
    ]
    write_jsonl(config.passages_output, passage_records)
    logger.info("Chunked into %d passages → %s", len(chunks), config.passages_output)

    client = make_client()
    combined_output = format_output_instruction(
        config.output_instruction, config.answer_instruction
    )

    keyword_template = load_text_prompt(config.prompt_keyword_extraction_path)
    pattern_template = load_text_prompt(config.prompt_pattern_generation_path)
    sample_template = load_text_prompt(config.prompt_sample_generation_path)
    harder_template = load_text_prompt(config.prompt_harder_sample_path)
    simpler_template = load_text_prompt(config.prompt_simpler_sample_path)
    judge_template = load_text_prompt(config.prompt_llm_judge_comparison_path)

    # Stage A.3: keywords
    kw_prompt = fill_prompt_template(
        keyword_template,
        task_instruction=config.task_instruction,
        demo_examples=str(demos),
    )
    kw_result = chat(
        client,
        model=config.model,
        temperature=config.generation_temperature,
        top_p=config.top_p,
        max_tokens=128,
        reasoning=config.reasoning,
        prompt=kw_prompt,
        prompt_name="keyword_extraction",
        print_llm_io=print_llm_io,
    )
    keywords = merge_domain_keywords(
        parse_keyword_list(kw_result.content or ""), config.domain
    )
    logger.info("Keywords: %s", keywords)

    # Stage A.4: BM25 retrieve
    retrieved = retrieve_passages(chunks, keywords, top_k=config.top_k)
    rng.shuffle(retrieved)
    logger.info("Retrieved %d passages", len(retrieved))
    if not retrieved:
        logger.error("BM25 returned no passages")
        return 1

    # Stage A.5: pattern
    pattern_prompt = fill_prompt_template(
        pattern_template,
        task_instruction=config.task_instruction,
        input_instruction=config.input_instruction,
        output_instruction=combined_output,
        demo_examples=str(demos),
    )
    pattern_result = chat(
        client,
        model=config.model,
        temperature=config.generation_temperature,
        top_p=config.top_p,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        prompt=pattern_prompt,
        prompt_name="pattern_generation",
        print_llm_io=print_llm_io,
    )
    pattern = (pattern_result.content or "").strip()
    logger.info("Pattern: %s", preview_text(pattern, max_len=120))

    # Stage A.6: generate samples
    demo_block = "\n".join(
        f"Demo Example {i}: {demo}" for i, demo in enumerate(demos)
    )
    raw_samples: list[dict[str, str]] = []
    gen_failures = 0
    for i in range(config.num_samples):
        passage = retrieved[i % len(retrieved)].text
        passage = passage[: min(config.passage_char_limit, len(passage))]
        prompt = fill_prompt_template(
            sample_template,
            task_instruction=config.task_instruction,
            input_instruction=config.input_instruction,
            output_instruction=combined_output,
            pattern=pattern,
            demo_block=demo_block,
            reference_passage=passage,
        )
        result = chat(
            client,
            model=config.model,
            temperature=config.generation_temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=prompt,
            prompt_name="sample_generation",
            print_llm_io=print_llm_io,
        )
        parsed = parse_sample_dict(result.content or "")
        if parsed is None:
            gen_failures += 1
            logger.warning("[%d/%d] sample parse failed", i + 1, config.num_samples)
            continue
        logger.info(
            "[%d/%d] generated input=%s",
            i + 1,
            config.num_samples,
            preview_text(parsed["input"]),
        )
        raw_samples.append(parsed)

    if not raw_samples:
        logger.error("No samples generated")
        return 1

    # Stage A.7: majority-vote validate
    validated: list[dict[str, str]] = []
    vote_failures = 0
    for idx, sample in enumerate(raw_samples, start=1):
        vote_prompt = f"{sample['input']}\n{combined_output}"
        candidates: list[str] = []
        for draw in range(config.vote_n):
            result = chat(
                client,
                model=config.model,
                temperature=config.vote_temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=vote_prompt,
                prompt_name=f"majority_vote_{draw + 1}",
                print_llm_io=print_llm_io,
            )
            candidates.append(result.content or "")
        before = sample["output"]
        consensus = majority_vote_output(
            sample=sample,
            candidate_outputs=candidates,
            answer_tag=config.answer_tag,
            numeric_tolerance=config.numeric_tolerance,
            rng=rng,
        )
        if consensus == before:
            # still count as validated; only flag soft failure when candidates empty
            if not any(c.strip() for c in candidates):
                vote_failures += 1
        validated.append({"input": sample["input"], "output": consensus})
        logger.info("[%d/%d] validated", idx, len(raw_samples))

    initial_records: list[dict[str, Any]] = []
    for i, sample in enumerate(validated):
        record: dict[str, Any] = {
            "id": f"{config.task_name}-{i}",
            "input": sample["input"],
            "output": sample["output"],
        }
        if include_extra_fields:
            record["model"] = config.model
            record["generated_at"] = utc_now()
        initial_records.append(
            project_record(
                record,
                MINIMUM_SAMPLE_KEYS,
                EXTRA_SAMPLE_KEYS,
                include_extra=include_extra_fields,
            )
        )
    write_jsonl(config.initial_output, initial_records)
    logger.info(
        "Initial dataset: %d samples → %s (gen_fail=%d vote_soft_fail=%d)",
        len(validated),
        config.initial_output,
        gen_failures,
        vote_failures,
    )

    llm_judge_fn = None
    if config.comparison_method == "llm_judge":
        llm_judge_fn = make_llm_judge(
            client, config, judge_template, print_llm_io=print_llm_io
        )

    # Stage B.1: initial binary eval
    initial_scored = evaluate_dataset(
        [{"input": s["input"], "output": s["output"]} for s in validated],
        client=client,
        config=config,
        combined_output_instruction=combined_output,
        n=1,
        temperature=config.inference_temperature,
        llm_judge_fn=llm_judge_fn,
        print_llm_io=print_llm_io,
        stage_name="initial",
    )
    labeled = []
    for sample in initial_scored:
        score = float(sample["score"])
        if score == 1.0:
            label = "solved"
        elif score == 0.0:
            label = "unsolved"
        else:
            label = "learnable"
        labeled.append(
            {
                "label": label,
                "sample": {"input": sample["input"], "output": sample["output"]},
            }
        )
    logger.info(
        "Initial eval labels: %s",
        {lab: sum(1 for x in labeled if x["label"] == lab) for lab in ("solved", "learnable", "unsolved")},
    )

    # Stage B.2: rewrite by difficulty
    rewritten = rewrite_samples(
        labeled,
        client=client,
        config=config,
        combined_output_instruction=combined_output,
        harder_template=harder_template,
        simpler_template=simpler_template,
        print_llm_io=print_llm_io,
    )

    # Optional post-rewrite majority vote (source always validates rewritten samples)
    rewritten_validated: list[dict[str, str]] = []
    for idx, sample in enumerate(rewritten, start=1):
        vote_prompt = f"{sample['input']}\n{combined_output}"
        candidates = []
        for draw in range(config.vote_n):
            result = chat(
                client,
                model=config.model,
                temperature=config.vote_temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=vote_prompt,
                prompt_name=f"rewrite_vote_{draw + 1}",
                print_llm_io=print_llm_io,
            )
            candidates.append(result.content or "")
        consensus = majority_vote_output(
            sample=sample,
            candidate_outputs=candidates,
            answer_tag=config.answer_tag,
            numeric_tolerance=config.numeric_tolerance,
            rng=rng,
        )
        rewritten_validated.append({"input": sample["input"], "output": consensus})
        logger.info("[%d/%d] rewrite validated", idx, len(rewritten))

    # Stage B.3: pass@n scoring
    final_scored = evaluate_dataset(
        rewritten_validated,
        client=client,
        config=config,
        combined_output_instruction=combined_output,
        n=config.scoring_n,
        temperature=config.scoring_temperature,
        llm_judge_fn=llm_judge_fn,
        print_llm_io=print_llm_io,
        stage_name="scoring",
    )

    # Stage B.4: categorize
    solved, learnable, unsolved = categorize_by_score(final_scored)
    logger.info(
        "Categorization: solved=%d learnable=%d unsolved=%d",
        len(solved),
        len(learnable),
        len(unsolved),
    )

    if config.enable_translation:
        logger.warning(
            "enable_translation=true but translation is out of scope for this "
            "minimal run; writing English categorized outputs unchanged"
        )

    def emit(path: Path, rows: list[dict[str, Any]]) -> None:
        out_rows = []
        for i, row in enumerate(rows):
            record = {
                "input": row["input"],
                "output": row["output"],
                "score": row["score"],
            }
            if include_extra_fields:
                record["id"] = f"{config.task_name}-final-{path.stem}-{i}"
                record["model"] = config.base_model
                record["generated_at"] = utc_now()
            out_rows.append(
                project_record(
                    record,
                    ("input", "output", "score"),
                    EXTRA_SAMPLE_KEYS,
                    include_extra=include_extra_fields,
                )
            )
        if out_rows:
            write_jsonl(path, out_rows)
            logger.info("Wrote %d rows → %s", len(out_rows), path)
        else:
            logger.info("No rows for %s (skipped empty file)", path.name)

    emit(config.solved_output, solved)
    emit(config.learnable_output, learnable)
    emit(config.unsolved_output, unsolved)

    failures = gen_failures
    if failures and (solved or learnable or unsolved or validated):
        logger.error("Completed with %d generation failures", failures)
        return 1
    if not (solved or learnable or unsolved):
        logger.error("No categorized outputs produced")
        return 1
    logger.info("Done. outputs under %s", config.output_dir)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DataArc local-document SDG (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/quick.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in JSONL outputs",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config.resolve())
        config = bind_run_output_dir(config)
        setup_logging(config.run_log)
        logger.info("Config: %s", args.config)
        logger.info("Run dir: %s", config.output_dir)
        return run_pipeline(
            config,
            include_extra_fields=args.include_extra_fields,
            print_llm_io=args.print_llm_io,
        )
    except Exception as exc:
        logging.basicConfig(level=logging.ERROR)
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
