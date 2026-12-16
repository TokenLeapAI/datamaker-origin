#!/usr/bin/env python3
"""InfoSeek: dual-agent research-tree HCSP synthesis (quick run)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import InfoseekConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.io_utils import append_jsonl, fill_prompt_template, load_text_prompt  # noqa: E402
from lib.parse import (  # noqa: E402
    extract_action_and_entity,
    extract_tree_and_href,
    find_href_for_entity,
    normalize_tree_record,
    parse_quality_decision,
)
from lib.wiki import (  # noqa: E402
    build_title_index,
    load_wiki_pages,
    page_content,
    resolve_roots,
)

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
_THINK = re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS = 2


@dataclass
class Stats:
    roots: int = 0
    trees_built: int = 0
    hop_rejected: int = 0
    quality_pass: int = 0
    quality_fail: int = 0
    construction_failures: int = 0
    generation_failures: int = 0


def setup_logging(config: InfoseekConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, mode="w", encoding="utf-8")
    file_handler.setLevel(getattr(logging, FILE_LOG_LEVEL.upper()))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(file_handler)
    return config.run_log


DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})


def _resolve_api_key() -> str:
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if value:
        return value
    raise RuntimeError("Set OPENAI_API_KEY before running.")


def _resolve_base_url() -> str:
    value = os.environ.get("OPENAI_BASE_URL", "").strip()
    return value or DEFAULT_OPENAI_BASE_URL


def _uses_openrouter_reasoning(base_url: str | None) -> bool:
    if not base_url:
        return False
    return "openrouter.ai" in base_url.lower()


def make_client() -> OpenAI:
    return OpenAI(api_key=_resolve_api_key(), base_url=_resolve_base_url())


def normalize_openrouter_reasoning(reasoning: Any) -> dict[str, Any] | None:
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return {"enabled": True} if reasoning else {"effort": "none"}
    if isinstance(reasoning, int):
        return {"max_tokens": reasoning}
    if isinstance(reasoning, str):
        return {"effort": reasoning}
    if isinstance(reasoning, dict):
        return reasoning
    raise TypeError(f"unsupported reasoning type {type(reasoning).__name__}")


def normalize_openai_reasoning_effort(reasoning: Any) -> str | None:
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return None if reasoning else "none"
    if isinstance(reasoning, str) and reasoning in OPENAI_REASONING_EFFORTS:
        return reasoning
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort in OPENAI_REASONING_EFFORTS:
            return effort
    return None


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def strip_think(text: str) -> str:
    return _THINK.sub("", text).strip()


def chat_with_retry(
    client: OpenAI,
    *,
    config: InfoseekConfig,
    prompt: str,
    prompt_name: str,
    temperature: float,
    max_tokens: int,
    print_llm_io: bool,
    parse_fn: Callable[[str], Any],
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, _ATTEMPTS + 1):
        log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
        try:
            kwargs: dict[str, Any] = {
                "model": config.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            base_url = str(getattr(client, "base_url", "") or "")
            if _uses_openrouter_reasoning(base_url):
                reasoning_payload = normalize_openrouter_reasoning(config.reasoning)
                if reasoning_payload is not None:
                    kwargs["extra_body"] = {"reasoning": reasoning_payload}
            else:
                effort = normalize_openai_reasoning_effort(config.reasoning)
                if effort is not None:
                    kwargs["reasoning_effort"] = effort
            response = client.chat.completions.create(**kwargs)
            raw = ""
            if response.choices:
                message = response.choices[0].message
                raw = (message.content if message is not None else None) or ""
            if not isinstance(raw, str):
                raw = str(raw)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("%s call failed attempt %d: %s", prompt_name, attempt, exc)
            continue
        text = strip_think(raw)
        log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
        try:
            return parse_fn(text)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("%s parse failed attempt %d: %s", prompt_name, attempt, exc)
    assert last_error is not None
    raise last_error


def _action_is_four(action: str) -> bool:
    lowered = action.lower()
    return "action 4" in lowered or lowered.strip() in {"4", "action4"}


def construct_tree_for_root(
    *,
    root_page: dict,
    title_to_info: dict[str, dict],
    config: InfoseekConfig,
    client: OpenAI,
    prompts: dict[str, str],
    print_llm_io: bool,
    item_id: str,
) -> dict[str, Any] | None:
    root_content = page_content(root_page, max_chars=config.page_max_chars)
    current_action: str | None = None
    current_search_tree: dict[str, Any] | None = None
    all_tree_states: list[dict[str, Any]] = []
    iter_num = 0

    while (current_action is None or not _action_is_four(current_action)) and iter_num < config.max_iters:
        iter_num += 1
        logger.info("[%s] iteration %d", item_id, iter_num)

        if current_search_tree is None:
            if iter_num > 2:
                logger.warning("[%s] no tree after early iterations; abort", item_id)
                break
            current_question = "No question yet. Let's use Action 1 to start the loop!"
            tree_structure_text = "None"
        else:
            current_question = str(current_search_tree.get("root", {}).get("question") or "")
            tree_structure_text = json.dumps(current_search_tree, ensure_ascii=False)

        planner_prompt = fill_prompt_template(
            prompts["planner"],
            current_question=current_question,
            current_tree_structure=tree_structure_text,
        )
        planner_prompt += (
            "\n\nIMPORTANT: Keep analysis under 4 short sentences. "
            "You MUST end with exactly these two lines:\n"
            "\\Actionboxed{Action N}\n"
            "\\Entityboxed{entity_name_or_Done_or_Quit}\n"
            "For quick runs, Action 4 / Done is allowed once the tree has at least "
            f"{config.min_hops} recorded expansion states."
        )
        try:
            action, entity = chat_with_retry(
                client,
                config=config,
                prompt=planner_prompt,
                prompt_name="planner",
                temperature=config.planner_temperature,
                max_tokens=config.planner_max_tokens,
                print_llm_io=print_llm_io,
                parse_fn=extract_action_and_entity,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] planner failed: %s", item_id, exc)
            return None

        current_action = action
        logger.info("[%s] planner action=%r entity=%r", item_id, action, entity)
        entity_l = entity.lower().strip()
        quit_entity = "quit" in entity_l
        done_entity = entity_l == "done" or (
            (_action_is_four(action) or "4" in action)
            and entity_l in {"done", "none", ""}
        )

        if current_search_tree is None:
            current_entity = root_page["title"]
            target_content = root_content
            if not action or "1" not in action:
                action = "Action 1"
                current_action = action
        else:
            if quit_entity:
                logger.info("[%s] planner Quit — reject construction", item_id)
                return None
            if done_entity or _action_is_four(action):
                logger.info("[%s] planner Done/terminate", item_id)
                break
            if not entity.strip():
                logger.warning("[%s] empty planner entity; stopping construction", item_id)
                break
            current_entity = entity
            href = find_href_for_entity(current_search_tree, current_entity)
            if not href or href not in title_to_info:
                logger.warning(
                    "[%s] missing page for entity=%r href=%r", item_id, current_entity, href
                )
                break
            target_content = page_content(title_to_info[href], max_chars=config.page_max_chars)

        tree_for_prompt = (
            "None"
            if current_search_tree is None
            else json.dumps(current_search_tree, ensure_ascii=False)
        )
        try:
            new_tree, new_href = chat_with_retry(
                client,
                config=config,
                prompt=fill_prompt_template(
                    prompts["browser"],
                    Current_Search_Tree=tree_for_prompt,
                    Entity_To_Expand=current_entity,
                    Action_To_Execute=action or "Action 1",
                    Target_Node_Page_Content=target_content,
                ),
                prompt_name="browser",
                temperature=config.browser_temperature,
                max_tokens=config.browser_max_tokens,
                print_llm_io=print_llm_io,
                parse_fn=extract_tree_and_href,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] browser failed: %s", item_id, exc)
            return None

        logger.info("[%s] browser href=%r tree=%s", item_id, new_href, bool(new_tree))
        if not new_href or new_href.lower() in {"none", "null", "done"}:
            logger.warning("[%s] browser returned non-expandable href=%r", item_id, new_href)
            break
        if new_href not in title_to_info:
            logger.warning("[%s] href %r not in wiki index", item_id, new_href)
            break
        linked = title_to_info[new_href]
        if len(linked.get("text") or "") < config.min_page_chars:
            logger.warning("[%s] linked page too short href=%r", item_id, new_href)
            break
        if not new_tree:
            logger.warning("[%s] failed to parse tree_boxed", item_id)
            break
        new_tree = normalize_tree_record(new_tree)
        if "root" not in new_tree:
            logger.warning("[%s] tree missing root", item_id)
            break
        current_search_tree = new_tree
        all_tree_states.append(new_tree["root"])
        logger.info(
            "[%s] tree updated question=%s",
            item_id,
            str(new_tree["root"].get("question", ""))[:100],
        )

    if not current_search_tree:
        return None
    current_search_tree["all_tree_states"] = all_tree_states
    current_search_tree["hop_num"] = len(all_tree_states)
    current_search_tree["root_title"] = root_page["title"]
    return current_search_tree


def run_pipeline(config: InfoseekConfig, *, print_llm_io: bool = False) -> int:
    setup_logging(config)
    logger.info("InfoSeek quick run starting model=%s", config.model)

    pages = load_wiki_pages(config.wiki_pages)
    title_to_info = build_title_index(pages)
    roots = resolve_roots(pages, list(config.root_titles), config.max_items)
    logger.info("loaded wiki_pages=%d roots=%d", len(pages), len(roots))

    prompts = {
        "planner": load_text_prompt(config.prompt_planner_path),
        "browser": load_text_prompt(config.prompt_browser_path),
        "quality": load_text_prompt(config.prompt_quality_path),
    }
    client = make_client()
    stats = Stats(roots=len(roots))

    for idx, root_page in enumerate(roots):
        item_id = f"root{idx}:{root_page['title']}"
        logger.info("stage construct tree for %s", item_id)
        tree = construct_tree_for_root(
            root_page=root_page,
            title_to_info=title_to_info,
            config=config,
            client=client,
            prompts=prompts,
            print_llm_io=print_llm_io,
            item_id=item_id,
        )
        if tree is None:
            stats.construction_failures += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "construct",
                    "reason": "construction_failed",
                    "root_title": root_page["title"],
                },
            )
            continue

        hop_num = int(tree.get("hop_num") or 0)
        if hop_num < config.min_hops:
            stats.hop_rejected += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "hop_filter",
                    "reason": "hop_num_too_small",
                    "root_title": root_page["title"],
                    "hop_num": hop_num,
                    "tree": tree,
                },
            )
            logger.info("[%s] reject hop_num=%d < %d", item_id, hop_num, config.min_hops)
            continue

        stats.trees_built += 1
        question = str(tree.get("root", {}).get("question") or "").strip()
        answer = str(tree.get("root", {}).get("entity") or root_page["title"]).strip()
        if not question:
            stats.construction_failures += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "construct",
                    "reason": "missing_question",
                    "root_title": root_page["title"],
                    "tree": tree,
                },
            )
            continue

        logger.info("stage quality check for %s", item_id)
        try:
            decision, analysis = chat_with_retry(
                client,
                config=config,
                prompt=fill_prompt_template(prompts["quality"], question=question),
                prompt_name="quality",
                temperature=config.quality_temperature,
                max_tokens=config.quality_max_tokens,
                print_llm_io=print_llm_io,
                parse_fn=parse_quality_decision,
            )
        except Exception as exc:  # noqa: BLE001
            stats.generation_failures += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "quality",
                    "reason": "quality_call_failed",
                    "root_title": root_page["title"],
                    "question": question,
                    "error": str(exc),
                },
            )
            continue

        if decision != "Pass":
            stats.quality_fail += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "quality",
                    "reason": "quality_fail",
                    "root_title": root_page["title"],
                    "question": question,
                    "analysis": analysis,
                },
            )
            logger.info("[%s] quality FAIL", item_id)
            continue

        stats.quality_pass += 1
        tree_out = dict(tree)
        tree_out["quality_analysis"] = analysis
        tree_out["model"] = config.model
        tree_out["generated_at"] = datetime.now(timezone.utc).isoformat()
        append_jsonl(config.trees_output, tree_out)
        append_jsonl(
            config.qa_output,
            {
                "question": question,
                "answer": answer,
                "hop_num": hop_num,
                "root_entity": answer,
                "root_title": root_page["title"],
            },
        )
        logger.info("[%s] KEEP hops=%d q=%s", item_id, hop_num, question[:100])

    logger.info(
        "done roots=%d trees=%d hop_rej=%d qa_pass=%d qa_fail=%d construct_fail=%d gen_fail=%d",
        stats.roots,
        stats.trees_built,
        stats.hop_rejected,
        stats.quality_pass,
        stats.quality_fail,
        stats.construction_failures,
        stats.generation_failures,
    )
    if stats.quality_pass == 0:
        return 1
    if stats.generation_failures > 0:
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="InfoSeek data pipeline (quick run)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config.resolve())
        config = bind_run_output_dir(config)
        return run_pipeline(config, print_llm_io=args.print_llm_io)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
