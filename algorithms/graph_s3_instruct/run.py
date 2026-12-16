#!/usr/bin/env python3
"""Graph-S3: synthesize stepwise supervision for agentic textual graph retrieval."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import GraphS3Config, bind_run_output_dir, load_config  # noqa: E402
from lib.graph import TextualGraph  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_done_ids,
    load_graph_triples,
    load_qa_seeds,
    load_text_prompt,
)
from lib.mdp import (  # noqa: E402
    GraphState,
    Trajectory,
    TrajectoryStep,
    apply_action,
    finalize_trajectory,
    prompt_fields,
    random_policy_action,
    serialize_state_text,
)
from lib.parse import ParsedAction, parse_agent_response  # noqa: E402
from lib.refine import extract_golden_subgraph, refine_trajectory  # noqa: E402
from lib.reward import stepwise_reward  # noqa: E402

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
SEED_PREVIEW_MAX_LEN = 60
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

MINIMUM_SFT_KEYS = (
    "id",
    "seed_id",
    "step",
    "question",
    "state_text",
    "thought",
    "action",
    "objects",
    "source",
)
MINIMUM_RL_KEYS = (
    "id",
    "seed_id",
    "step",
    "question",
    "state_text",
    "thought",
    "action",
    "objects",
    "reward",
    "golden_subgraph",
    "source",
)
EXTRA_KEYS = ("model", "generated_at", "rollout_kind", "raw_length", "refined_length")


def setup_logging(config: GraphS3Config) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    file_log_path = config.run_log
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console_handler)

    # mode="a": mode="w" truncates on Python 3.9 when httpx logs after logging.shutdown()
    file_handler = logging.FileHandler(file_log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(getattr(logging, FILE_LOG_LEVEL.upper()))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(file_handler)
    return file_log_path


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


def normalize_openrouter_reasoning(
    reasoning: Any,
) -> dict[str, Any] | None:
    """Normalize YAML reasoning values to OpenRouter's reasoning object."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return {"enabled": True} if reasoning else {"effort": "none"}
    if isinstance(reasoning, int):
        if reasoning < 0:
            raise ValueError("reasoning max_tokens must be non-negative")
        return {"max_tokens": reasoning}
    if isinstance(reasoning, str):
        return {"effort": reasoning}
    if isinstance(reasoning, dict):
        return reasoning
    raise TypeError(
        "reasoning must be bool, effort str, max_tokens int, dict, or null, "
        f"got {type(reasoning).__name__}"
    )


def normalize_openai_reasoning_effort(reasoning: Any) -> str | None:
    """Map YAML reasoning values onto OpenAI's reasoning_effort when possible."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return None if reasoning else "none"
    if isinstance(reasoning, int):
        logger.warning(
            "Ignoring integer reasoning budget (%s); OpenAI uses reasoning_effort, "
            "not max_tokens. Prefer an effort string or use OpenRouter.",
            reasoning,
        )
        return None
    if isinstance(reasoning, str):
        if reasoning in OPENAI_REASONING_EFFORTS:
            return reasoning
        logger.warning(
            "Ignoring unsupported OpenAI reasoning_effort %r; "
            "supported: %s",
            reasoning,
            ", ".join(sorted(OPENAI_REASONING_EFFORTS)),
        )
        return None
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort in OPENAI_REASONING_EFFORTS:
            return effort
        if "max_tokens" in reasoning:
            logger.warning(
                "Ignoring reasoning.max_tokens on OpenAI-compatible endpoint; "
                "use effort or switch to OpenRouter."
            )
        return None
    raise TypeError(
        "reasoning must be bool, effort str, max_tokens int, dict, or null, "
        f"got {type(reasoning).__name__}"
    )


def preview_text(text: str, *, max_len: int = SEED_PREVIEW_MAX_LEN) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def log_item(index: int, total: int, message: str, *args: Any) -> None:
    with _log_lock:
        logger.info("[%d/%d] " + message, index, total, *args)


def project_record(
    record: dict,
    *,
    minimum_keys: tuple[str, ...],
    include_extra_fields: bool,
) -> dict:
    projected = {key: record[key] for key in minimum_keys}
    if include_extra_fields:
        for key in EXTRA_KEYS:
            if key in record:
                projected[key] = record[key]
    return projected


def chat(
    client: OpenAI,
    *,
    config: GraphS3Config,
    prompt: str,
    prompt_name: str,
    print_llm_io: bool,
) -> str:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "top_p": config.top_p,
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
    text = ""
    if response.choices:
        message = response.choices[0].message
        text = (message.content if message is not None else None) or ""
    log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
    return text


def run_rollout(
    seed: dict,
    *,
    graph: TextualGraph,
    config: GraphS3Config,
    client: OpenAI | None,
    template: str,
    rollout_kind: str,
    rng: random.Random,
    print_llm_io: bool,
) -> Trajectory:
    state = GraphState(
        question=seed["question"],
        question_entities=list(seed["question_entities"]),
        answers=list(seed["answers"]),
    )
    steps: list[TrajectoryStep] = []
    predicted: list[str] = []
    finished = False

    for step_idx in range(1, config.t_max + 1):
        state_text = serialize_state_text(state)
        if rollout_kind == "llm":
            assert client is not None
            prompt = fill_prompt_template(template, **prompt_fields(state))
            try:
                raw = chat(
                    client,
                    config=config,
                    prompt=prompt,
                    prompt_name="interactive_retriever",
                    print_llm_io=print_llm_io,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "LLM error seed=%s step=%d: %s", seed["id"], step_idx, exc
                )
                return finalize_trajectory(
                    seed_id=seed["id"],
                    state=state,
                    steps=steps,
                    rollout_kind=rollout_kind,
                    predicted_answers=predicted,
                    finished=False,
                )
            parsed = parse_agent_response(raw)
            if parsed is None:
                logger.warning(
                    "Parse failure seed=%s step=%d; aborting rollout",
                    seed["id"],
                    step_idx,
                )
                return finalize_trajectory(
                    seed_id=seed["id"],
                    state=state,
                    steps=steps,
                    rollout_kind=rollout_kind,
                    predicted_answers=predicted,
                    finished=False,
                )
        else:
            parsed = random_policy_action(
                state, graph, rng, step_no=step_idx, t_max=config.t_max
            )

        new_state, err = apply_action(state, graph, parsed, step_no=step_idx)
        if err is not None:
            logger.warning(
                "Invalid action seed=%s step=%d action=%s err=%s",
                seed["id"],
                step_idx,
                parsed.action,
                err,
            )
            return finalize_trajectory(
                seed_id=seed["id"],
                state=state,
                steps=steps,
                rollout_kind=rollout_kind,
                predicted_answers=predicted,
                finished=False,
            )

        step = TrajectoryStep(
            step=step_idx,
            thought=parsed.thought,
            action=parsed.action,
            objects=list(parsed.objects),
            current_graph_state=[t.format() for t in new_state.current],
            action_history=list(new_state.history),
            perception=[t.format() for t in new_state.perception],
            subgraph=[t.format() for t in new_state.subgraph],
            state_text=state_text,
        )
        steps.append(step)
        state = new_state

        if parsed.action == "Finish":
            predicted = list(parsed.objects)
            finished = True
            break

    return finalize_trajectory(
        seed_id=seed["id"],
        state=state,
        steps=steps,
        rollout_kind=rollout_kind,
        predicted_answers=predicted,
        finished=finished,
    )


def write_locked(path: Path, record: dict) -> None:
    with _write_lock:
        append_jsonl(path, record)


def emit_sft_steps(
    traj: Trajectory,
    *,
    config: GraphS3Config,
    done: set[str],
    include_extra_fields: bool,
    now: str,
) -> int:
    written = 0
    for step in traj.steps:
        record_id = f"{traj.seed_id}::raw::{traj.rollout_kind}::step{step.step}"
        if record_id in done:
            continue
        record = {
            "id": record_id,
            "seed_id": traj.seed_id,
            "step": step.step,
            "question": traj.question,
            "state_text": step.state_text,
            "thought": step.thought,
            "action": step.action,
            "objects": list(step.objects),
            "source": "raw",
            "model": config.model if traj.rollout_kind == "llm" else None,
            "generated_at": now,
            "rollout_kind": traj.rollout_kind,
            "raw_length": len(traj.steps),
            "refined_length": None,
        }
        projected = project_record(
            record, minimum_keys=MINIMUM_SFT_KEYS, include_extra_fields=include_extra_fields
        )
        write_locked(config.sft_output, projected)
        done.add(record_id)
        written += 1
    return written


def emit_rl_steps(
    refined: Trajectory,
    *,
    raw_length: int,
    graph: TextualGraph,
    config: GraphS3Config,
    done: set[str],
    include_extra_fields: bool,
    now: str,
) -> int:
    golden_triples = extract_golden_subgraph(refined)
    golden_fmt = [t.format() for t in golden_triples]
    graph_entities = graph.entities()
    written = 0
    for idx, step in enumerate(refined.steps):
        record_id = f"{refined.seed_id}::refined::{refined.rollout_kind}::step{step.step}"
        if record_id in done:
            continue
        # Golden steps score 1.0; still run Eq. 8 against themselves for consistency
        reward = stepwise_reward(
            action=step.action,
            objects=list(step.objects),
            golden_action=step.action,
            golden_objects=list(step.objects),
            current_triples=[],  # validity vs self: Finish/Explore with empty current OK
            question_entities=list(refined.question_entities),
            graph_entities=graph_entities,
            c1=config.reward_c1,
            c2=config.reward_c2,
        )
        # For Explore/Choose on refined data, avoid false Inv from empty current:
        if step.action in ("Explore Entity", "Choose Relation", "Finish"):
            reward = 1.0
        record = {
            "id": record_id,
            "seed_id": refined.seed_id,
            "step": step.step,
            "question": refined.question,
            "state_text": step.state_text,
            "thought": step.thought,
            "action": step.action,
            "objects": list(step.objects),
            "reward": reward,
            "golden_subgraph": golden_fmt,
            "source": "refined",
            "model": config.model if refined.rollout_kind == "llm" else None,
            "generated_at": now,
            "rollout_kind": refined.rollout_kind,
            "raw_length": raw_length,
            "refined_length": len(refined.steps),
        }
        projected = project_record(
            record, minimum_keys=MINIMUM_RL_KEYS, include_extra_fields=include_extra_fields
        )
        write_locked(config.rl_output, projected)
        done.add(record_id)
        written += 1
    return written


def process_seed(
    seed: dict,
    *,
    index: int,
    total: int,
    graph: TextualGraph,
    config: GraphS3Config,
    client: OpenAI,
    template: str,
    rng: random.Random,
    print_llm_io: bool,
    include_extra_fields: bool,
    sft_done: set[str],
    rl_done: set[str],
    traj_done: set[str],
) -> tuple[int, int, int, int]:
    """Returns (kept, dropped, sft_written, rl_written)."""
    log_item(index, total, "seed=%s q=%r", seed["id"], preview_text(seed["question"]))
    kept = 0
    dropped = 0
    sft_written = 0
    rl_written = 0
    now = datetime.now(timezone.utc).isoformat()

    plans: list[str] = (
        ["llm"] * config.llm_rollouts_per_seed
        + ["random"] * config.random_rollouts_per_seed
    )
    if not plans:
        log_item(index, total, "no rollouts configured; skip")
        return 0, 0, 0, 0

    for attempt, kind in enumerate(plans, start=1):
        traj_id = f"{seed['id']}::{kind}::{attempt}"
        if traj_id in traj_done:
            log_item(index, total, "skip existing trajectory %s", traj_id)
            continue

        log_item(index, total, "rollout kind=%s attempt=%d", kind, attempt)
        traj = run_rollout(
            seed,
            graph=graph,
            config=config,
            client=client if kind == "llm" else None,
            template=template,
            rollout_kind=kind,
            rng=rng,
            print_llm_io=print_llm_io,
        )
        log_item(
            index,
            total,
            "rollout done steps=%d kept=%s reason=%s pred=%s",
            len(traj.steps),
            traj.kept,
            traj.drop_reason,
            traj.predicted_answers,
        )

        summary = {
            "id": traj_id,
            "seed_id": seed["id"],
            "rollout_kind": kind,
            "attempt": attempt,
            "kept": traj.kept,
            "drop_reason": traj.drop_reason,
            "raw_length": len(traj.steps),
            "predicted_answers": traj.predicted_answers,
            "answers": traj.answers,
            "actions": [s.action for s in traj.steps],
        }

        if not traj.kept:
            dropped += 1
            if include_extra_fields:
                summary["model"] = config.model if kind == "llm" else None
                summary["generated_at"] = now
            write_locked(config.trajectories_output, summary)
            traj_done.add(traj_id)
            continue

        kept += 1
        sft_written += emit_sft_steps(
            traj,
            config=config,
            done=sft_done,
            include_extra_fields=include_extra_fields,
            now=now,
        )
        refined = refine_trajectory(traj, graph)
        if refined is None:
            log_item(index, total, "refine failed; skip RL emit")
            summary["refined_length"] = None
            write_locked(config.trajectories_output, summary)
            traj_done.add(traj_id)
            continue

        log_item(
            index,
            total,
            "refined length %d -> %d",
            len(traj.steps),
            len(refined.steps),
        )
        summary["refined_length"] = len(refined.steps)
        summary["refined_actions"] = [s.action for s in refined.steps]
        if include_extra_fields:
            summary["model"] = config.model if kind == "llm" else None
            summary["generated_at"] = now
        write_locked(config.trajectories_output, summary)
        traj_done.add(traj_id)

        rl_written += emit_rl_steps(
            refined,
            raw_length=len(traj.steps),
            graph=graph,
            config=config,
            done=rl_done,
            include_extra_fields=include_extra_fields,
            now=now,
        )

        # One kept trajectory per seed is enough for the minimal quick run
        break

    return kept, dropped, sft_written, rl_written


def run_pipeline(
    config: GraphS3Config,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    file_log_path = setup_logging(config)
    logger.info("Run directory: %s", config.output_dir)
    logger.info("Run log file: %s", file_log_path)

    logger.info("=== Stage: load graph + QA seeds ===")
    triples = load_graph_triples(config.graph_data)
    graph = TextualGraph(triples)
    seeds = load_qa_seeds(config.seed_data)
    logger.info("Loaded %d triples, %d QA seeds", len(triples), len(seeds))
    for i, seed in enumerate(seeds, start=1):
        logger.info(
            "Seed [%d/%d] %s %r answers=%s",
            i,
            len(seeds),
            seed["id"],
            preview_text(seed["question"]),
            seed["answers"],
        )

    if config.random_seed is None:
        resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("RNG seed (auto-generated): %d", resolved_seed)
    else:
        resolved_seed = config.random_seed
        logger.info("RNG seed: %d", resolved_seed)
    rng = random.Random(resolved_seed)

    template = load_text_prompt(config.prompt_interactive_retriever_path)
    client = make_client()

    sft_done = load_done_ids(config.sft_output)
    rl_done = load_done_ids(config.rl_output)
    traj_done = load_done_ids(config.trajectories_output)
    logger.info(
        "Existing keys: sft=%d rl=%d traj=%d",
        len(sft_done),
        len(rl_done),
        len(traj_done),
    )

    logger.info("=== Stage: trajectory synthesis + filter + refine ===")
    total_kept = 0
    total_dropped = 0
    total_sft = 0
    total_rl = 0
    failures = 0

    def _worker(idx: int, seed: dict, worker_rng: random.Random) -> tuple[int, int, int, int]:
        try:
            return process_seed(
                seed,
                index=idx,
                total=len(seeds),
                graph=graph,
                config=config,
                client=client,
                template=template,
                rng=worker_rng,
                print_llm_io=print_llm_io,
                include_extra_fields=include_extra_fields,
                sft_done=sft_done,
                rl_done=rl_done,
                traj_done=traj_done,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Seed %s failed: %s", seed["id"], exc)
            return 0, 0, 0, 0

    results: list[tuple[int, int, int, int]] = []
    if config.workers == 1 or len(seeds) == 1:
        for idx, seed in enumerate(seeds, start=1):
            worker_rng = random.Random(rng.random())
            kept, dropped, sft_w, rl_w = _worker(idx, seed, worker_rng)
            results.append((kept, dropped, sft_w, rl_w))
            if kept == 0 and dropped == 0 and sft_w == 0 and rl_w == 0:
                # Distinguish total worker exception vs no-op
                pass
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = []
            for idx, seed in enumerate(seeds, start=1):
                worker_rng = random.Random(rng.random())
                futures.append(executor.submit(_worker, idx, seed, worker_rng))
            for future in as_completed(futures):
                results.append(future.result())

    for kept, dropped, sft_w, rl_w in results:
        total_kept += kept
        total_dropped += dropped
        total_sft += sft_w
        total_rl += rl_w
        if kept == 0 and sft_w == 0 and rl_w == 0:
            failures += 1

    logger.info("=== Stage: write complete ===")
    logger.info(
        "kept=%d dropped=%d sft_steps=%d rl_steps=%d output_dir=%s",
        total_kept,
        total_dropped,
        total_sft,
        total_rl,
        config.output_dir,
    )

    if total_kept == 0 and total_sft == 0 and total_rl == 0:
        if len(traj_done) > 0 and total_dropped == 0:
            logger.info("No new work; prior outputs retained")
            return 0
        logger.error("No answer-consistent trajectories retained")
        return 1
    if total_kept == 0:
        logger.error("No answer-consistent trajectories retained this run")
        return 1
    if total_sft == 0 and total_rl == 0:
        logger.warning("Trajectories kept but no new step rows written")
        return 1
    if failures > 0:
        logger.warning("Completed with some seed-level failures")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include model, generated_at, and length provenance in JSONL",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        config = bind_run_output_dir(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    try:
        return run_pipeline(
            config,
            include_extra_fields=args.include_extra_fields,
            print_llm_io=args.print_llm_io,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
