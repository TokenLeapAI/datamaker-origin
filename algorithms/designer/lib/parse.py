"""Parse DESIGNER LLM JSON outputs."""

from __future__ import annotations

from typing import Any

from lib.json_extract import extract_json_value


def parse_logic(raw: str, *, seed_id: str) -> dict[str, Any]:
    obj = extract_json_value(raw)
    if not isinstance(obj, dict):
        raise ValueError("logic response must be object")
    summary = obj.get("summary")
    steps = obj.get("steps")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("logic missing summary")
    if not isinstance(steps, list) or not steps:
        raise ValueError("logic missing steps")
    cleaned_steps = [str(s).strip() for s in steps if str(s).strip()]
    if not cleaned_steps:
        raise ValueError("logic steps empty")
    discipline = obj.get("discipline", "Other")
    difficulty = obj.get("difficulty", "Hard")
    return {
        "logic_id": f"logic_{seed_id}",
        "seed_question_id": seed_id,
        "summary": summary.strip(),
        "steps": cleaned_steps,
        "discipline": str(discipline).strip() or "Other",
        "difficulty": str(difficulty).strip() or "Hard",
    }


def parse_synthesis(raw: str) -> dict[str, str]:
    obj = extract_json_value(raw)
    if not isinstance(obj, dict):
        raise ValueError("synthesis response must be object")
    logic_id = obj.get("selected_logic_id")
    question = obj.get("question")
    if not isinstance(logic_id, str) or not logic_id.strip():
        raise ValueError("missing selected_logic_id")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("missing question")
    rationale = obj.get("rationale", "")
    if rationale is None:
        rationale = ""
    return {
        "selected_logic_id": logic_id.strip(),
        "question": question.strip(),
        "rationale": str(rationale).strip(),
    }


def parse_response(raw: str) -> dict[str, str]:
    obj = extract_json_value(raw)
    if not isinstance(obj, dict):
        raise ValueError("response synthesis must be object")
    cot = obj.get("chain_of_thought") or obj.get("reasoning") or obj.get("cot")
    answer = obj.get("answer") or obj.get("final_answer")
    if not isinstance(cot, str) or not cot.strip():
        raise ValueError("missing chain_of_thought")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("missing answer")
    return {"chain_of_thought": cot.strip(), "answer": answer.strip()}
