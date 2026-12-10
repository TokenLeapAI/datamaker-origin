"""Actor stage: ReAct trajectories, filter, sliding window, ShareGPT pack."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from lib.env import PaperEnv
from lib.io_utils import fill_prompt_template
from lib.parse import ParseError, parse_actor_turn

VALID_ACTIONS = {"Retrieve", "Query", "Answer"}


def _format_action(action_type: str, kwargs: dict[str, Any]) -> str:
    parts = []
    for key, value in kwargs.items():
        parts.append(f"{key}={value!r}")
    return f"{action_type}({', '.join(parts)})"


def _is_valid_action(action_type: str, kwargs: dict[str, Any]) -> tuple[bool, str]:
    if action_type not in VALID_ACTIONS:
        return False, f"undefined action_type={action_type}"
    if action_type == "Retrieve":
        if "query" not in kwargs:
            return False, "Retrieve requires query"
        if "limit" in kwargs and not isinstance(kwargs["limit"], int):
            return False, "Retrieve.limit must be int"
        unknown = set(kwargs) - {"query", "limit"}
        if unknown:
            return False, f"undefined parameters: {sorted(unknown)}"
        return True, ""
    if action_type == "Query":
        if "sql" not in kwargs:
            return False, "Query requires sql"
        unknown = set(kwargs) - {"sql"}
        if unknown:
            return False, f"undefined parameters: {sorted(unknown)}"
        return True, ""
    if action_type == "Answer":
        if "answer" not in kwargs:
            return False, "Answer requires answer"
        unknown = set(kwargs) - {"answer"}
        if unknown:
            return False, f"undefined parameters: {sorted(unknown)}"
        return True, ""
    return False, "unknown"


def collect_trajectory(
    example: dict[str, Any],
    *,
    env: PaperEnv,
    template: str,
    chat_fn: Callable[..., str],
    max_turns: int,
) -> dict[str, Any]:
    system_prompt = fill_prompt_template(
        template,
        {
            "question": example["question"],
            "answer_format": example["answer_format"],
            "anchor_pdf": str(example.get("anchor_pdf") or []),
            "conference": str(example.get("conference") or []),
        },
    )
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": system_prompt, "kind": "instruction"}
    ]
    turns: list[dict[str, Any]] = []
    history_for_llm = system_prompt

    for turn_idx in range(max_turns):
        response = chat_fn(
            prompt=history_for_llm + "\n\nProduce the next Thought and Action.",
            prompt_name=f"actor_turn_{turn_idx}",
        )
        try:
            thought, action_type, kwargs = parse_actor_turn(response)
            valid, err = _is_valid_action(action_type, kwargs)
        except ParseError as exc:
            thought, action_type, kwargs = "", "Invalid", {}
            valid, err = False, str(exc)

        assistant_text = response.strip()
        if not assistant_text.startswith("Thought:"):
            assistant_text = (
                f"Thought: {thought}\nAction: {_format_action(action_type, kwargs)}"
                if thought
                else response.strip()
            )

        messages.append(
            {
                "role": "assistant",
                "content": assistant_text,
                "kind": "action",
                "action_type": action_type,
                "valid": valid,
                "error": err,
            }
        )
        turns.append(
            {
                "turn": turn_idx,
                "thought": thought,
                "action_type": action_type,
                "kwargs": kwargs,
                "valid": valid,
                "error": err,
            }
        )

        if not valid:
            observation = f"ERROR: {err}"
            messages.append(
                {"role": "user", "content": observation, "kind": "observation"}
            )
            history_for_llm += f"\n\nAssistant:\n{assistant_text}\n\nObservation:\n{observation}"
            continue

        if action_type == "Answer":
            messages.append(
                {
                    "role": "user",
                    "content": "TASK_COMPLETE",
                    "kind": "terminal",
                }
            )
            break

        if action_type == "Retrieve":
            observation = env.retrieve(
                str(kwargs["query"]), kwargs.get("limit")
            )
        else:
            observation = env.query(str(kwargs["sql"]))
        messages.append(
            {"role": "user", "content": observation, "kind": "observation"}
        )
        history_for_llm += (
            f"\n\nAssistant:\n{assistant_text}\n\nObservation:\n{observation}"
        )
    else:
        # hit max turns without Answer
        messages.append(
            {
                "role": "user",
                "content": "ERROR: max turns reached without Answer",
                "kind": "observation",
            }
        )

    return {
        "example_uuid": example["uuid"],
        "messages": messages,
        "turns": turns,
        "ended_with_answer": any(
            t["action_type"] == "Answer" and t["valid"] for t in turns
        ),
    }


def sliding_window_sharegpt(
    trajectory: dict[str, Any],
    *,
    window_size: int,
    model: str,
    drop_invalid_ending: bool = True,
) -> list[dict[str, Any]]:
    """Chunk trajectory into ShareGPT conversations with window size.

    Paper: window size 5 over the message list; remove instruction data that
    ends with a wrong action; keep prior wrong actions for correction.
    """
    messages = trajectory["messages"]
    # Build alternating human/gpt conversation from user+assistant pairs,
    # starting after the initial instruction.
    conversation: list[dict[str, str]] = []
    pair_meta: list[bool] = []  # whether assistant action was valid

    i = 0
    # First user message is the instruction
    if not messages or messages[0]["role"] != "user":
        return []
    conversation.append({"from": "human", "value": messages[0]["content"]})
    i = 1
    while i < len(messages):
        msg = messages[i]
        if msg["role"] == "assistant":
            conversation.append({"from": "gpt", "value": msg["content"]})
            pair_meta.append(bool(msg.get("valid", False)))
            i += 1
            if i < len(messages) and messages[i]["role"] == "user":
                # observation / terminal as next human turn (except TASK_COMPLETE alone)
                content = messages[i]["content"]
                if content != "TASK_COMPLETE":
                    conversation.append({"from": "human", "value": content})
                i += 1
        else:
            i += 1

    if len(conversation) < 2:
        return []

    # Sliding windows over conversation turns with size window_size (messages).
    records: list[dict[str, Any]] = []
    n = len(conversation)
    # Each window ends on a gpt turn
    gpt_indices = [idx for idx, turn in enumerate(conversation) if turn["from"] == "gpt"]
    generated_at = datetime.now(timezone.utc).isoformat()

    for window_index, end_idx in enumerate(gpt_indices):
        start_idx = max(0, end_idx - window_size + 1)
        window = conversation[start_idx : end_idx + 1]
        if not window or window[-1]["from"] != "gpt":
            continue
        # Map which assistant validity this ending gpt corresponds to
        gpt_order = gpt_indices.index(end_idx)
        ended_valid = pair_meta[gpt_order] if gpt_order < len(pair_meta) else False
        if drop_invalid_ending and not ended_valid:
            continue
        records.append(
            {
                "id": f"{trajectory['example_uuid']}-w{window_index}",
                "example_uuid": trajectory["example_uuid"],
                "conversations": window,
                "window_index": window_index,
                "ended_valid": ended_valid,
                "model": model,
                "generated_at": generated_at,
            }
        )
    return records
