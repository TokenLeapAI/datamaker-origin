"""Parse filter / identifier / generator / checker model outputs."""

from __future__ import annotations

from typing import Any

from lib.domains import ALL_DOMAINS
from lib.json_extract import extract_json_value


def _yn(value: Any, *, field: str) -> str:
    if isinstance(value, bool):
        return "Y" if value else "N"
    if not isinstance(value, str):
        raise ValueError(f"{field} must be Y/N string")
    cleaned = value.strip().upper()
    if cleaned in {"Y", "YES", "TRUE", "1"}:
        return "Y"
    if cleaned in {"N", "NO", "FALSE", "0"}:
        return "N"
    if cleaned.startswith("Y"):
        return "Y"
    if cleaned.startswith("N"):
        return "N"
    raise ValueError(f"{field} must be Y or N, got {value!r}")


def parse_filter(raw: str) -> dict[str, str]:
    obj = extract_json_value(raw)
    if not isinstance(obj, dict):
        raise ValueError("filter response must be a JSON object")
    if "qualified" not in obj:
        raise ValueError("filter response missing 'qualified'")
    thought = obj.get("thought", "")
    if thought is None:
        thought = ""
    if not isinstance(thought, str):
        thought = str(thought)
    return {
        "thought": thought.strip(),
        "qualified": _yn(obj["qualified"], field="qualified"),
    }


def parse_identifier(raw: str, *, max_personas: int) -> dict[str, Any]:
    obj = extract_json_value(raw)
    if not isinstance(obj, dict):
        raise ValueError("identifier response must be a JSON object")
    domain = obj.get("domain")
    persona = obj.get("persona")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("identifier missing domain")
    domain = domain.strip()
    if domain not in ALL_DOMAINS:
        # Tolerate minor punctuation drift
        for candidate in ALL_DOMAINS:
            if candidate.lower() == domain.lower():
                domain = candidate
                break
        else:
            raise ValueError(f"unknown domain: {domain}")
    if isinstance(persona, list):
        personas = [str(p).strip() for p in persona if str(p).strip()]
    elif isinstance(persona, str):
        personas = [p.strip() for p in persona.split(",") if p.strip()]
    else:
        raise ValueError("identifier missing persona")
    if not personas:
        raise ValueError("identifier returned empty persona list")
    if max_personas < 1:
        raise ValueError("max_personas must be >= 1")
    personas = personas[:max_personas]
    thought = obj.get("thought", "")
    if thought is None:
        thought = ""
    if not isinstance(thought, str):
        thought = str(thought)
    return {
        "thought": thought.strip(),
        "domain": domain,
        "personas": personas,
    }


def parse_generator(raw: str) -> dict[str, str]:
    obj = extract_json_value(raw)
    if not isinstance(obj, dict):
        raise ValueError("generator response must be a JSON object")
    question = obj.get("question")
    answer = obj.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("generator missing question")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("generator missing answer")
    thought = obj.get("thought", "")
    if thought is None:
        thought = ""
    if not isinstance(thought, str):
        thought = str(thought)
    return {
        "thought": thought.strip(),
        "question": question.strip(),
        "answer": answer.strip(),
    }


def parse_checker(raw: str) -> dict[str, str]:
    obj = extract_json_value(raw)
    if not isinstance(obj, dict):
        raise ValueError("checker response must be a JSON object")
    for key in ("has_context", "answer_correctness", "info_leakage"):
        if key not in obj:
            raise ValueError(f"checker missing {key}")
    thought = obj.get("thought", "")
    if thought is None:
        thought = ""
    if not isinstance(thought, str):
        thought = str(thought)
    return {
        "thought": thought.strip(),
        "has_context": _yn(obj["has_context"], field="has_context"),
        "answer_correctness": _yn(
            obj["answer_correctness"], field="answer_correctness"
        ),
        "info_leakage": _yn(obj["info_leakage"], field="info_leakage"),
    }


def _mentions_material(question: str) -> bool:
    lowered = question.casefold()
    return any(
        phrase in lowered
        for phrase in (
            "according to the material",
            "according to the text",
            "according to the passage",
            "based on the material",
            "based on the text",
            "based on the passage",
        )
    )


def apply_has_context_standin(result: dict[str, str], question: str) -> dict[str, str]:
    """Upstream GPT-4.1-mini marks self-contained questions as has_context=Y.

    With a weaker OpenRouter flash model, has_context is often inverted. If the
    model says N but the question already names enough background (≥12 tokens)
    and does not cite the material, flip to Y. Documented in IMPLEMENTATION.md.
    """
    updated = dict(result)
    if updated.get("has_context") != "N":
        return updated
    tokens = question.split()
    if len(tokens) >= 12 and not _mentions_material(question):
        updated["has_context"] = "Y"
        updated["has_context_standin"] = "flipped_n_to_y"
    return updated


def checker_passes(result: dict[str, str]) -> bool:
    return (
        result["answer_correctness"] == "Y"
        and result["info_leakage"] == "N"
        and result["has_context"] == "Y"
    )
